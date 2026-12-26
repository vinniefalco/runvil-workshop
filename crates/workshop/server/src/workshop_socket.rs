//! The `/ws` WebSocket endpoint: one persistent socket for the
//! workshop's downstream JSON - unsolicited status updates from the
//! status bus, model catalog pushes, and workbench snapshots - plus the
//! inbound Model-menu events.
//!
//! A client upgrades `GET /ws` once. The Model-menu events arrive on
//! that socket. `{"type":"select_model","model":"..."}` selects the
//! chat model: the menu validates the id against the retained catalog and
//! publishes the fresh workbench snapshot, handled inline because a map
//! lookup and a broadcast send cost microseconds; an unknown model is
//! refused with an `error` frame. `{"type":"refresh_models"}` reloads
//! direct credentials and publishes the provider catalog. The chat
//! session uses `/agents/ws`.
//!
//! One task owns the socket: a single `select!` loop reads inbound frames
//! and writes every outbound frame itself - no outbox channel, no writer
//! task. Status updates from the status subsystem, catalog pushes and
//! workbench snapshots from the menu subsystem flow as they publish. On
//! connect the session first sends the retained status, catalog, and
//! workbench snapshots, honoring the delivery contract's resend promise
//! (see `workshop-protocol`) - the UI boots from this socket alone, with
//! zero HTTP state fetches; after that the buses forward as they publish,
//! and a session too slow to drain them skips ahead to the newest
//! snapshot rather than slowing the producers.
//!
//! The status channel is reached through the subsystem registry
//! ([`SocketState::registry`]), not named directly: an unregistered
//! slot degrades the session to no status frames rather than failing it.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::Router;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use futures_util::future::BoxFuture;
use futures_util::stream::{FuturesUnordered, StreamExt};
use serde::Deserialize as _;
use serde_json::Value;
use workshop_menu::{CatalogBus, MenuBus, MenuHandles};
use workshop_protocol::SelectModelFrame;
use workshop_registry::{Registration, Registry, RouteRegistrarAdapter, StatusChannel};
use workshop_support::recv_or_pending;

use crate::direct::Direct;
use crate::error::AppError;
use crate::websocket::{SocketState, encode_frame, forward_broadcast, send_error, send_frame};

/// Registers the `/ws` route into the registry, merged into the server's
/// API router. The upgrade answers immediately and then outlives any
/// deadline, so none applies. The returned guard keeps the registration
/// alive; the composition root holds it for the process lifetime.
pub(crate) fn register(registry: &Registry, state: &SocketState) -> Registration {
    registry.register_routes(Arc::new(RouteRegistrarAdapter::new({
        let state = state.clone();
        move || {
            Router::new()
                .route("/ws", get(upgrade))
                .with_state(state.clone())
        }
    })))
}

/// Connection ids for log correlation, handed out in connection order.
static NEXT_CONNECTION: AtomicU64 = AtomicU64::new(1);

// Poll discovery alongside socket I/O, with at most one request per session.
type Refresh = BoxFuture<'static, (Option<Value>, Result<(), String>)>;

/// Logs the connection close when the connection task ends, however it
/// ends, so the connection loop's exit paths need no cleanup calls.
struct ConnectionLog {
    connection: u64,
}

impl Drop for ConnectionLog {
    fn drop(&mut self) {
        tracing::info!(connection = self.connection, "workshop socket closed");
    }
}

/// Upgrades a `GET /ws` request to a WebSocket connection. A foreign
/// `Origin` is refused with 403: WS upgrades bypass Sec-Fetch in older
/// browsers, so the server's loopback origin policy guards the upgrade
/// itself.
async fn upgrade(
    State(state): State<SocketState>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    if !state.origin_allowed(&headers) {
        return AppError::CrossSite.into_response();
    }
    ws.on_upgrade(move |socket| run_connection(socket, state))
}

/// Runs one connection until the socket closes or fails: a single
/// `select!` loop owning the socket for both reading and writing.
async fn run_connection(mut socket: WebSocket, state: SocketState) {
    let connection = NEXT_CONNECTION.fetch_add(1, Ordering::Relaxed);
    tracing::info!(connection, "workshop socket opened");
    let _closed = ConnectionLog { connection };

    // Subscribe before snapshotting, so an update emitted between the two
    // arrives at least once; the possible duplicate is harmless because
    // status and catalog frames are complete snapshots. Every bus comes
    // from the registry's state collection: unregistered is a graceful
    // no-op, so the branch below pends forever instead of failing.
    let status = state.registry().state::<dyn StatusChannel>();
    let handles = state.registry().state::<MenuHandles>();
    let catalog = handles.as_deref().map(MenuHandles::catalog);
    let menu = handles.as_deref().map(MenuHandles::menu);
    let mut status_rx = status.as_ref().map(|channel| channel.subscribe());
    let mut catalog_rx = catalog.map(CatalogBus::subscribe);
    let mut menu_rx = menu.map(MenuBus::subscribe);
    // The delivery contract resends the current status, catalog, and
    // workbench snapshots on reconnect; the buses retain the newest copy
    // for exactly this send, so the UI boots with zero HTTP state fetches.
    let join = status.as_ref().and_then(|channel| channel.latest());
    if let Some(update) = join
        && !send_frame(&mut socket, &update.frame()).await
    {
        return;
    }
    if let Some(catalog) = catalog.and_then(CatalogBus::latest)
        && !send_frame(&mut socket, &catalog.frame()).await
    {
        return;
    }
    if let Some(snapshot) = menu.and_then(MenuBus::latest)
        && !send_frame(&mut socket, &snapshot.frame()).await
    {
        return;
    }
    if let Some(message) = state.registry().state::<Direct>().and_then(|d| d.failure()) {
        send_error(&mut socket, None, &message).await;
    }

    let mut refresh = FuturesUnordered::<Refresh>::new();
    // The buses close only when the server state tears down; a closed bus
    // drops its receiver, which leaves its branch pending rather than
    // spinning the loop on `Closed`. An unregistered bus has no receiver
    // from the start, so its branch never runs.
    loop {
        let open = tokio::select! {
            // Biased, buses first: draining them ahead of inbound bounds
            // their staleness at one frame, and the client sends at human
            // pace, so inbound can never starve.
            biased;
            // The ephemeral path: bounded broadcasts. A lagged receiver
            // skips ahead to the retained window, which is a resync
            // because every status and catalog frame is a complete
            // snapshot.
            received = recv_or_pending(&mut status_rx) => {
                forward_broadcast(received, &mut status_rx, &mut socket, "status", |u| {
                    encode_frame(&u.frame())
                })
                .await
            }
            received = recv_or_pending(&mut catalog_rx) => {
                forward_broadcast(received, &mut catalog_rx, &mut socket, "catalog", |c| {
                    encode_frame(&c.frame())
                })
                .await
            }
            received = recv_or_pending(&mut menu_rx) => {
                forward_broadcast(received, &mut menu_rx, &mut socket, "menu", |s| {
                    encode_frame(&s.frame())
                })
                .await
            }
            Some((id, result)) = refresh.next(), if !refresh.is_empty() => {
                if let Err(message) = result {
                    send_error(&mut socket, id.as_ref(), message).await;
                }
                true
            }
            inbound = socket.recv() => match inbound {
                Some(Ok(Message::Text(text))) => {
                    handle_frame(&state, &text, &mut socket, &mut refresh).await;
                    true
                }
                // Binary frames are ignored here; pings and pongs are answered by
                // axum itself.
                Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Binary(_))) => true,
                Some(Ok(Message::Close(_))) | None => false,
                Some(Err(error)) => {
                    tracing::warn!(connection, %error, "workshop socket failed");
                    false
                }
            },
        };
        if !open {
            break;
        }
    }
}

/// Refusals echo the request id when supplied.
async fn handle_frame(
    state: &SocketState,
    text: &str,
    socket: &mut WebSocket,
    refresh: &mut FuturesUnordered<Refresh>,
) {
    let frame: Value = match serde_json::from_str(text) {
        Ok(frame) => frame,
        Err(error) => {
            send_error(socket, None, format!("invalid JSON frame: {error}")).await;
            return;
        }
    };
    // The event id, echoed on the refusal so the client can correlate it.
    // Absent and null both mean untagged.
    let id = frame.get("id").filter(|id| !id.is_null());
    match frame.get("type").and_then(Value::as_str) {
        Some("refresh_models") => {
            let Some(direct) = state.registry().state::<Direct>() else {
                send_error(socket, id, "The direct model service is unavailable.").await;
                return;
            };
            if !refresh.is_empty() {
                send_error(socket, id, "A model refresh is already in progress.").await;
                return;
            }
            let id = id.cloned();
            refresh.push(Box::pin(
                async move { (id, direct.refresh().await.map(|_| ())) },
            ));
        }
        Some("select_model") => {
            let Ok(request) = SelectModelFrame::deserialize(&frame) else {
                send_error(socket, id, "select_model needs a \"model\" string").await;
                return;
            };
            let Some(handles) = state.registry().state::<MenuHandles>() else {
                send_error(socket, id, "the model menu is unavailable").await;
                return;
            };
            if let Err(refusal) = handles.menu().set_selected(&request.model) {
                send_error(socket, id, refusal.to_string()).await;
            }
        }
        _ => {
            send_error(
                socket,
                id,
                "unknown frame type; expected \"select_model\" or \"refresh_models\"",
            )
            .await;
        }
    }
}
