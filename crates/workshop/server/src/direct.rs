//! One shared selection and provider pool. Only startup and explicit refresh
//! read credentials or contact providers for discovery.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use futures_util::{StreamExt, stream};
use runvil_client::{Broker, BrokerConfig, BrokerPool, Model, WebSearchResource};
use runvil_keys::{KeyStore, ModelSourceState, ResolvedSecrets};
use runvil_types::{Error, ModelDescriptor, ModelId, ModelRole, ModelWorkload};
use serde_json::{Value, json};
use workshop_protocol::Activity;
use workshop_registry::{BackgroundTaskAdapter, Push, Registration, Registry, ShutdownHandle};

const LOGIN: &str = "Configure a provider with `runvil login`, then choose Refresh models.";
const DISCOVERY: &str = "Could not list chat models. Check the connection and `runvil login`, then choose Refresh models.";

type Settings = (ResolvedSecrets, Option<WebSearchResource>);
type Current = Result<Catalog, &'static str>;

pub(crate) struct Direct {
    load: Arc<dyn Fn() -> Result<Settings, Error> + Send + Sync>,
    pool: BrokerPool,
    refresh: tokio::sync::Mutex<()>,
    current: Mutex<Option<Current>>,
    push: Option<Push>,
}

struct Catalog {
    models: BTreeMap<String, Model>,
    default: String,
    roles: BrokerConfig,
    active: Option<Arc<Broker>>,
    search: Option<WebSearchResource>,
    /// Redacted warning when at least one provider failed while others succeeded.
    warning: Option<String>,
}

impl Direct {
    pub(crate) fn new() -> Self {
        Self::with_loader(|| {
            // Test servers also start background tasks. They must never consult
            // the operator's environment, credential manager or vault.
            if cfg!(any(test, feature = "test-fixtures")) {
                return Ok((ResolvedSecrets::default(), None));
            }
            let store = KeyStore::open_default();
            let settings = store.resolve()?;
            let search = brave(&settings);
            Ok((settings, search))
        })
    }

    fn with_loader(load: impl Fn() -> Result<Settings, Error> + Send + Sync + 'static) -> Self {
        Self {
            load: Arc::new(load),
            pool: BrokerPool::default(),
            refresh: tokio::sync::Mutex::new(()),
            current: Mutex::new(None),
            push: None,
        }
    }

    #[cfg(any(test, feature = "test-fixtures"))]
    pub(crate) fn fixture(base_url: &str, key: &str) -> Result<Self, String> {
        if !runvil_client::BaseUrl::new(base_url).is_ok_and(|url| url.is_loopback()) {
            return Err("Direct fixture requires a loopback API root.".into());
        }
        let store = KeyStore::in_memory();
        store
            .set_base_url("openai", Some(base_url))
            .map_err(|_| "Invalid fixture URL.")?;
        if !key.is_empty() {
            store
                .set("openai", key)
                .map_err(|_| "Invalid fixture key.")?;
        }
        Ok(Self::with_loader(move || {
            Ok((store.resolver().with_environment(|_| None).resolve()?, None))
        }))
    }

    pub(crate) fn register(mut self, registry: &Registry) -> [Registration; 2] {
        self.push = Some(registry.push());
        let direct = Arc::new(self);
        let state = registry.register_state(direct.clone());
        let boot = registry.register_task(Arc::new(BackgroundTaskAdapter::new(move || {
            let direct = direct.clone();
            let task = tokio::spawn(async move {
                let _ = direct.refresh().await;
            });
            ShutdownHandle::new(move || async move {
                task.abort();
                let _ = task.await;
            })
        })));
        [state, boot]
    }

    fn current(&self) -> MutexGuard<'_, Option<Current>> {
        self.current.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Serialize through publication, so a late discovery cannot overwrite
    /// another refresh. Already issued brokers keep their immutable routes.
    pub(crate) async fn refresh(&self) -> Result<Vec<ModelDescriptor>, String> {
        let _gate = self.refresh.lock().await;
        let load = self.load.clone();
        let next = match tokio::task::spawn_blocking(move || load()).await {
            Ok(Ok((settings, search))) => discover(&self.pool, settings, search).await,
            _ => Err(
                "Could not read Runvil credentials. Check `runvil login`, then choose Refresh models.",
            ),
        };
        let result = next
            .as_ref()
            .map(|catalog| {
                let mut models: Vec<_> = catalog.models.iter().collect();
                models.sort_by_key(|(key, _)| *key != &catalog.default);
                models
                    .into_iter()
                    .map(|(_, model)| model.model_info().clone())
                    .collect::<Vec<_>>()
            })
            .map_err(|e| (*e).to_owned());
        let warning = next
            .as_ref()
            .ok()
            .and_then(|catalog| catalog.warning.clone());
        *self.current() = Some(next);
        if let Some(push) = &self.push {
            match &result {
                Ok(models) => {
                    push.push_models_catalog(models.iter().map(model_record).collect());
                    if let Some(warning) = &warning {
                        push.push_failure(
                            "Models partially unavailable",
                            warning,
                            Activity::General,
                        );
                    } else {
                        push.push_idle();
                    }
                }
                Err(message) => {
                    push.push_models_catalog(Vec::new());
                    push.push_failure("Models unavailable", message, Activity::General);
                }
            }
        }
        result
    }

    /// The menu pick overrides the saved default for both model and role selection.
    /// Existing selections that still appear in a refreshed catalog remain active
    /// in `MenuBus::reconcile_catalog`.
    pub(crate) fn selected(&self, slug: &str) -> Result<(Arc<Broker>, ModelDescriptor), String> {
        let mut current = self.current();
        let catalog = current
            .as_mut()
            .ok_or(LOGIN)?
            .as_mut()
            .map_err(|e| (*e).to_owned())?;
        let model = catalog.models.get(slug).ok_or(
            "The selected model is unavailable. Choose Refresh models and select a chat model.",
        )?;
        let config = catalog
            .roles
            .clone()
            .with_model(model.clone())
            .with_role(ModelRole::Default, model.clone());
        let broker = self
            .pool
            .prepare(config, catalog.active.as_ref())
            .map_err(|_| "Check the selected model and role settings in `runvil login`.")?;
        catalog.active = Some(broker.clone());
        Ok((broker, model.model_info().clone()))
    }

    pub(crate) fn default_slug(&self) -> Option<String> {
        Some(self.current().as_ref()?.as_ref().ok()?.default.clone())
    }

    /// Replayed on reconnect even if another status replaced the startup error
    /// or partial-discovery warning.
    pub(crate) fn failure(&self) -> Option<String> {
        match self.current().as_ref()? {
            Ok(catalog) => catalog.warning.clone(),
            Err(message) => Some((*message).to_owned()),
        }
    }

    /// Only for trusted Plugin resources. The serialized value contains the key.
    pub(crate) fn web_search(&self) -> Option<WebSearchResource> {
        self.current().as_ref()?.as_ref().ok()?.search.clone()
    }
}

fn brave(settings: &ResolvedSecrets) -> Option<WebSearchResource> {
    let search = settings.brave()?;
    let key = search.key.clone()?;
    WebSearchResource::brave(key)
        .with_base_url(search.base_url.url())
        .ok()
}

/// Only the first slash separates the endpoint from an upstream name like `org/model`.
pub(crate) fn slug(id: &ModelId) -> String {
    format!("{}/{}", id.server(), id.name())
}

/// Both HTTP and socket consumers see the same allow-listed fields.
pub(crate) fn model_record(info: &ModelDescriptor) -> Value {
    json!({
        "id": slug(info.id()), "object": "model", "kind": "chat",
        "description": info.description(), "provider": info.provider(),
        "context": info.context(), "max_output": info.max_output(),
    })
}

async fn discover(
    pool: &BrokerPool,
    settings: ResolvedSecrets,
    search: Option<WebSearchResource>,
) -> Current {
    let mut failed_providers = Vec::new();
    let listing_endpoints: Vec<_> = settings
        .model_sources()
        .iter()
        .filter_map(|source| match &source.state {
            ModelSourceState::Ready(ep) => Some((source.entry.id.clone(), ep.clone())),
            ModelSourceState::Unconfigured => None,
            ModelSourceState::Invalid(_) => {
                failed_providers.push(source.entry.id.clone());
                None
            }
        })
        .collect();
    if listing_endpoints.is_empty() {
        return Err(if failed_providers.is_empty() {
            LOGIN
        } else {
            DISCOVERY
        });
    }

    let mut configured = Vec::with_capacity(listing_endpoints.len());
    for (_, ep) in &listing_endpoints {
        configured.push(ep.clone());
        if let Some(sibling) = ep.responses_sibling() {
            configured.push(sibling);
        }
    }
    let mut roles = BrokerConfig::new(configured);
    // `model_sources` yields OpenAI once, and `fetch_route_models` returns both routes.
    let listings = stream::iter(listing_endpoints)
        .map(|(provider_id, ep)| {
            let pool = pool.clone();
            async move {
                let Ok(client) = pool.client(ep) else {
                    return (provider_id, Vec::new(), true);
                };
                let Ok(Ok(infos)) =
                    tokio::time::timeout(Duration::from_secs(10), client.fetch_route_models())
                        .await
                else {
                    return (provider_id, Vec::new(), true);
                };
                let mut skipped = false;
                let handles = infos
                    .into_iter()
                    .filter(|info| info.kind() == Some(ModelWorkload::Chat))
                    .filter_map(|info| {
                        if let Ok(model) = client.model_from_info(info) {
                            Some((slug(model.model_id()), model))
                        } else {
                            skipped = true;
                            None
                        }
                    })
                    .collect();
                (provider_id, handles, skipped)
            }
        })
        .buffer_unordered(8)
        .collect::<Vec<_>>()
        .await;
    let mut models = BTreeMap::new();
    for (provider_id, handles, had_error) in listings {
        if had_error {
            failed_providers.push(provider_id);
        }
        for (key, model) in handles {
            models.insert(key, model);
        }
    }
    // Compare endpoint and upstream separately: "openai" should precede
    // "openai-responses" even though '-' sorts before the slug separator.
    let mut default = slug(
        models
            .values()
            .map(Model::model_id)
            .min()
            .ok_or(DISCOVERY)?,
    );
    for role in ModelRole::ALL {
        let Some(selector) = settings.role_models.get(role.as_str()) else {
            continue;
        };
        let Ok((_, id)) = roles.resolve_model(selector) else {
            continue;
        };
        let Some(model) = models.get(&slug(&id)) else {
            continue;
        };
        if role == ModelRole::Default {
            default = slug(&id);
        } else {
            roles = roles.with_role(role, model.clone());
        }
    }
    let warning = if failed_providers.is_empty() {
        None
    } else {
        failed_providers.sort();
        failed_providers.dedup();
        Some(format!(
            "Could not refresh {}. Check the connection and `runvil login`, then choose Refresh models.",
            failed_providers.join(", ")
        ))
    };
    Ok(Catalog {
        models,
        default,
        roles,
        active: None,
        search,
        warning,
    })
}

#[cfg(test)]
mod tests;
