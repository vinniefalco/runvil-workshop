use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::http::{HeaderMap, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use runvil_client::Dialect;
use runvil_types::{InferenceBroker, InferenceRequest};
use workshop_menu::{CatalogBus, MenuBus};

use super::*;

fn direct(store: &KeyStore) -> Direct {
    let store = store.clone();
    Direct::with_loader(move || {
        let settings = store.resolver().with_environment(|_| None).resolve()?;
        let search = brave(&settings);
        Ok((settings, search))
    })
}

async fn serve(app: Router) -> String {
    let (addr, _task) = workshop_support::fixtures::serve(app).await;
    format!("http://{addr}")
}

async fn chat(headers: HeaderMap, Json(body): Json<Value>) -> &'static str {
    assert_eq!(headers["authorization"], "Bearer mock-model-key");
    assert_eq!(body["model"], "team/pick");
    concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    )
}

#[tokio::test]
async fn boot_and_refresh_use_direct_credentials_roles_and_live_model_facts() {
    let count = Arc::new(AtomicUsize::new(0));
    let requests = count.clone();
    let root = serve(
        Router::new()
            .route(
                "/models",
                get(move |headers: HeaderMap| async move {
                    assert_eq!(headers["authorization"], "Bearer mock-model-key");
                    requests.fetch_add(1, Ordering::Relaxed);
                    Json(json!({"data": [
                        {"id": "team/default"}, {"id": "team/pick", "context": 32768},
                        {"id": "fast", "max_output": 512}, {"id": "embed", "kind": "embedding"}
                    ]}))
                }),
            )
            .route("/chat/completions", post(chat)),
    )
    .await;
    let store = KeyStore::in_memory();
    store.set("openai", "mock-model-key").unwrap();
    store.set_base_url("openai", Some(&root)).unwrap();
    store.set("brave", "mock-search-key").unwrap();
    store
        .set_role(ModelRole::Default, Some("openai/team/default"))
        .unwrap();
    store
        .set_role(ModelRole::Fast, Some("openai-responses/fast"))
        .unwrap();

    let registry = Registry::new();
    let catalog = CatalogBus::new();
    let menu = MenuBus::direct(catalog.clone());
    let _menu = workshop_menu::register(&registry, &catalog, &menu);
    let _direct = direct(&store).register(&registry);
    let mut snapshots = menu.subscribe();
    let boot = registry.tasks()[0].spawn();
    let snapshot = tokio::time::timeout(Duration::from_secs(5), snapshots.recv())
        .await
        .unwrap()
        .unwrap();
    boot.shutdown().await;
    let service = registry.require::<Direct>().unwrap();
    assert_eq!(catalog.latest().unwrap().models.len(), 6);
    assert_eq!(
        service.default_slug().as_deref(),
        Some("openai/team/default")
    );
    assert_eq!(snapshot.selected_model, service.default_slug());
    assert!(snapshot.chat_ready && service.web_search().is_some());
    menu.set_selected("openai/team/pick").unwrap();
    let (broker, info) = service.selected("openai/team/pick").unwrap();
    let selection = broker.model_selection();
    assert_eq!(selection.selected_model.as_ref(), Some(info.id()));
    assert_eq!(selection.role_models[&ModelRole::Default], *info.id());
    let fast = &selection.role_models[&ModelRole::Fast];
    assert_eq!(slug(fast), "openai-responses/fast");
    let facts = broker.models().await.unwrap();
    assert_eq!(facts.get(fast).unwrap().max_output().unwrap().get(), 512);
    assert_eq!(facts.get(info.id()), Some(&info));
    assert_eq!(info.context().unwrap().get(), 32768);
    let reply = broker
        .infer(InferenceRequest::prompt(info.id, "hi"), None)
        .await
        .unwrap();
    assert_eq!(reply.visible_text(), "ok");
    assert!(Arc::ptr_eq(
        &broker,
        &service.selected("openai/team/pick").unwrap().0
    ));
    assert_eq!(count.load(Ordering::Relaxed), 1);
    service.refresh().await.unwrap();
    assert_eq!(count.load(Ordering::Relaxed), 2);
    assert_eq!(
        menu.latest().unwrap().selected_model.as_deref(),
        Some("openai/team/pick")
    );
}

#[tokio::test]
async fn refresh_retires_old_routes_and_redacts_provider_errors() {
    let root = serve(
        Router::new()
            .route(
                "/local/models",
                get(|headers: HeaderMap| async move {
                    assert!(!headers.contains_key("authorization"));
                    Json(json!({"data":[{"id":"model"}]}))
                }),
            )
            .route(
                "/bad/models",
                get(|| async { (StatusCode::UNAUTHORIZED, "echo private-key") }),
            ),
    )
    .await;
    let store = KeyStore::in_memory();
    let service = direct(&store);
    assert!(
        service
            .refresh()
            .await
            .unwrap_err()
            .contains("runvil login")
    );
    store
        .upsert_custom_endpoint(
            "office",
            "Office",
            &format!("{root}/local"),
            Dialect::OpenAi,
            None,
        )
        .unwrap();
    store
        .upsert_custom_endpoint(
            "bad",
            "Bad",
            &format!("{root}/bad"),
            Dialect::OpenAi,
            Some("private-key"),
        )
        .unwrap();
    assert_eq!(service.refresh().await.unwrap().len(), 1);
    assert!(
        !service
            .selected("bad/private-key")
            .unwrap_err()
            .contains("private-key")
    );
    store.remove("office").unwrap();
    let (issued, info) = service.selected("office/model").unwrap();
    let error = service.refresh().await.unwrap_err();
    assert!(error.contains("runvil login"));
    assert!(!error.contains("private-key") && !error.contains(&root));
    assert_eq!(service.failure(), Some(error.as_str()));
    assert!(service.default_slug().is_none());
    assert!(service.selected("office/model").is_err());
    assert!(issued.models().await.unwrap().get(info.id()).is_some());
}

#[tokio::test]
async fn invalid_only_url_reports_discovery_failure_instead_of_login() {
    let store = KeyStore::in_memory();
    let service = Direct::with_loader(move || {
        let settings = store
            .resolver()
            .environment_only()
            .with_environment(|name| (name == "OPENAI_BASE_URL").then(|| "ftp://bad.test".into()))
            .resolve()?;
        Ok((settings, None))
    });
    let error = service.refresh().await.unwrap_err();
    assert_eq!(error, DISCOVERY);
}
