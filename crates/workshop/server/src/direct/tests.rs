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
    assert_eq!(service.failure().as_deref(), Some(error.as_str()));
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

#[tokio::test]
async fn edge_spaced_names_keep_exact_ids_across_both_openai_routes_and_fast_role() {
    let seen = Arc::new(std::sync::Mutex::new(Vec::<(String, Value)>::new()));
    let seen_chat = Arc::clone(&seen);
    let seen_resp = Arc::clone(&seen);
    let root = serve(
        Router::new()
            .route(
                "/models",
                get(|| async {
                    Json(json!({"data": [
                        {"id": " team/my model ", "max_output": 777},
                        {"id": "team/my model", "max_output": 555}
                    ]}))
                }),
            )
            .route(
                "/chat/completions",
                post(move |Json(body): Json<Value>| {
                    let seen_chat = Arc::clone(&seen_chat);
                    async move {
                        seen_chat.lock().unwrap().push(("/chat/completions".into(), body["model"].clone()));
                        concat!(
                            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"chat-ok\"},\"finish_reason\":\"stop\"}]}\n\n",
                            "data: [DONE]\n\n"
                        )
                    }
                }),
            )
            .route(
                "/responses",
                post(move |Json(body): Json<Value>| {
                    let seen_resp = Arc::clone(&seen_resp);
                    async move {
                        seen_resp.lock().unwrap().push(("/responses".into(), body["model"].clone()));
                        concat!(
                            "event: response.completed\n",
                            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"status\":\"completed\",\"output\":[{\"id\":\"m1\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"resp-ok\"}]}],\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}}\n\n"
                        )
                    }
                }),
            ),
    )
    .await;

    let store = KeyStore::in_memory();
    store.set("openai", "edge-key").unwrap();
    store.set_base_url("openai", Some(&root)).unwrap();
    store
        .set_role(ModelRole::Fast, Some("openai/team/my model"))
        .unwrap();

    let catalog = CatalogBus::new();
    let menu = MenuBus::direct(catalog.clone());
    let registry = Registry::new();
    let _menu = workshop_menu::register(&registry, &catalog, &menu);
    let _direct = direct(&store).register(&registry);
    let service = registry.require::<Direct>().unwrap();
    service.refresh().await.unwrap();

    for (pick, route, expected_name) in [
        (
            "openai/ team/my model ",
            "/chat/completions",
            " team/my model ",
        ),
        ("openai/team/my model", "/chat/completions", "team/my model"),
        (
            "openai-responses/ team/my model ",
            "/responses",
            " team/my model ",
        ),
        (
            "openai-responses/team/my model",
            "/responses",
            "team/my model",
        ),
    ] {
        menu.set_selected(pick).unwrap();
        let (broker, info) = service.selected(pick).unwrap();
        assert_eq!(slug(info.id()), pick);
        assert_eq!(info.id().name(), expected_name);
        let selection = broker.model_selection();
        assert_eq!(selection.selected_model.as_ref(), Some(info.id()));
        assert_eq!(selection.role_models[&ModelRole::Default], *info.id());
        let fast = &selection.role_models[&ModelRole::Fast];
        assert_eq!(fast.name(), "team/my model");
        let list = broker.models().await.unwrap();
        assert_eq!(list.get(fast).unwrap().max_output().unwrap().get(), 555);
        broker
            .infer(InferenceRequest::prompt(info.id().clone(), "hi"), None)
            .await
            .unwrap();
        assert_eq!(seen.lock().unwrap().last().unwrap().0, route);
        assert_eq!(seen.lock().unwrap().last().unwrap().1, expected_name);
    }

    // Active surviving selection stays selected when saved Default changes on refresh.
    store
        .set_role(ModelRole::Default, Some("openai/team/my model"))
        .unwrap();
    menu.set_selected("openai/ team/my model ").unwrap();
    service.refresh().await.unwrap();
    assert_eq!(
        service.default_slug().as_deref(),
        Some("openai/team/my model")
    );
    assert_eq!(
        menu.latest().unwrap().selected_model.as_deref(),
        Some("openai/ team/my model ")
    );
}

#[tokio::test]
async fn partial_discovery_warning_preserves_healthy_models_and_clears_on_recovery() {
    let fail_gemini = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let fail_flag = Arc::clone(&fail_gemini);
    let root = serve(
        Router::new()
            .route(
                "/openai/models",
                get(|| async { Json(json!({"data": [{"id": "ok-model"}]})) }),
            )
            .route(
                "/gemini/models",
                get(move || {
                    let fail = fail_flag.load(Ordering::Relaxed);
                    async move {
                        if fail {
                            Json(json!({
                                "models": [{"name": "models/gem-a", "supportedGenerationMethods": ["generateContent"]}],
                                "nextPageToken": "loop"
                            }))
                        } else {
                            Json(json!({
                                "models": [{"name": "models/gem-a", "supportedGenerationMethods": ["generateContent"]}]
                            }))
                        }
                    }
                }),
            ),
    )
    .await;

    let store = KeyStore::in_memory();
    store.set("openai", "oai-secret").unwrap();
    store
        .set_base_url("openai", Some(&format!("{root}/openai")))
        .unwrap();
    store.set("gemini", "gem-secret").unwrap();
    store
        .set_base_url("gemini", Some(&format!("{root}/gemini")))
        .unwrap();

    let service = direct(&store);
    let models = service.refresh().await.unwrap();
    assert!(models.iter().any(|m| slug(m.id()) == "openai/ok-model"));
    let warning = service.failure().expect("expected partial warning");
    assert!(warning.contains("gemini"), "warning={warning}");
    assert!(!warning.contains("gem-secret") && !warning.contains(&root));

    fail_gemini.store(false, Ordering::Relaxed);
    let recovered = service.refresh().await.unwrap();
    assert!(recovered.iter().any(|m| slug(m.id()) == "gemini/gem-a"));
    assert!(service.failure().is_none());
}

#[tokio::test]
async fn in_flight_request_completes_when_refresh_fails() {
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let started_cb = Arc::clone(&started);
    let release_cb = Arc::clone(&release);
    let root = serve(
        Router::new()
            .route(
                "/models",
                get(|| async { Json(json!({"data": [{"id": "m"}]})) }),
            )
            .route(
                "/chat/completions",
                post(move || {
                    let started_cb = Arc::clone(&started_cb);
                    let release_cb = Arc::clone(&release_cb);
                    async move {
                        started_cb.notify_one();
                        release_cb.notified().await;
                        concat!(
                            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
                            "data: [DONE]\n\n"
                        )
                    }
                }),
            ),
    )
    .await;

    let store = KeyStore::in_memory();
    store.set("openai", "key").unwrap();
    store.set_base_url("openai", Some(&root)).unwrap();
    let service = direct(&store);
    service.refresh().await.unwrap();
    let (broker, info) = service.selected("openai/m").unwrap();
    let task = tokio::spawn(async move {
        broker
            .infer(InferenceRequest::prompt(info.id, "hi"), None)
            .await
    });
    started.notified().await;
    store.remove("openai").unwrap();
    store.set_base_url("openai", None).unwrap();
    assert!(service.refresh().await.is_err());
    assert!(service.selected("openai/m").is_err());
    release.notify_one();
    assert_eq!(task.await.unwrap().unwrap().visible_text(), "ok");
}
