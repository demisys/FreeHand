"""Named, human-managed model connections. Flat settings remain the active connection for CLI compatibility."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
from typing import Any
import uuid
import urllib.error

from freehand import session
from freehand.runtime import auth, claude, providers
from freehand.workbench import WorkbenchError, endpoint, require, validate_advanced


def config_of(settings: dict) -> dict:
    return {k: deepcopy(settings[k]) for k in session.CONNECTION_SETTINGS if k in settings}


def label(config: dict) -> str:
    if config.get("provider") == providers.COPILOT:
        return "GitHub Copilot"
    if config.get("provider") == providers.CLAUDE:
        return "Claude subscription"
    if config.get("gateway"):
        return "Gateway"
    name, base, env = identity(config)[:3]
    found = session.service_of(name, base)
    if found and env == identity(session.SERVICES[found])[2]:
        return session.SERVICES[found]["label"]
    return "Current connection"


def identity(config: dict) -> tuple:
    name = config.get("provider") or providers.RESPONSES
    prov = providers.get(name)
    base = str(config.get("api_base") or prov.api_base).rstrip("/")
    mode = config.get("auth") or "auto"
    if mode == "auto" and (name != providers.RESPONSES or base != prov.api_base.rstrip("/")):
        mode = "api_key"
    return (name, base, providers.key_env(config, prov) or "", mode,
            config.get("gateway"))


def materialize(settings: dict) -> dict:
    """Migration happens only on an explicit write; merely opening Settings changes no files."""
    data = deepcopy(settings)
    profiles = data.setdefault("connections", {})
    require(isinstance(profiles, dict) and len(profiles) <= 100, "Invalid connection profiles.")
    require(all(isinstance(cid, str) and isinstance(p, dict) and isinstance(p.get("name"), str)
                and isinstance(p.get("config"), dict) for cid, p in profiles.items()),
            "Each saved connection needs an ID, a name and a configuration object.")
    cid = data.get("active_connection")
    if not cid or cid not in profiles:
        require(len(profiles) < 100, "Choose an active connection in config.json before adding another.")
        # The same ID each time, until a write keeps it: a picker lists it, and the pick comes back with it.
        own = uuid.uuid5(uuid.NAMESPACE_OID, json.dumps(config_of(data), sort_keys=True)).hex[:12]
        cid = next(i for i in ("current", own, uuid.uuid4().hex[:12]) if i not in profiles)
        profiles[cid] = {"name": label(config_of(data)), "config": config_of(data)}
        data["active_connection"] = cid
    session.sync_connection(data)
    return data


def activate(data: dict, cid: str) -> None:
    require(cid in data["connections"], "Connection not found.", 404)
    # Only the outgoing active connection's profile is brought in step with the flat settings; the incoming one
    # already was (materialize), and copying the flat settings over it would drop a model mutate just wrote.
    if cid != data.get("active_connection"):
        session.sync_connection(data)
    for key in session.CONNECTION_SETTINGS:
        data.pop(key, None)
    data.update(deepcopy(data["connections"][cid]["config"]))
    data.setdefault("provider", providers.RESPONSES)
    data["active_connection"] = cid


def switch_provider(settings: dict, name: str, extra: dict) -> tuple[dict, list[str]]:
    data = materialize(settings)
    config = {"provider": name, **{k: v for k, v in extra.items() if v is not None}}
    changed = identity(config) != identity(config_of(data))
    dropped = [k for k in session.PROVIDER_SETTINGS if k in data and k not in extra] if changed else []
    found = next((cid for cid, p in data["connections"].items()
                  if identity(p["config"]) == identity(config)), None)
    if found:
        activate(data, found)
    else:
        cid = uuid.uuid4().hex[:12]
        data["connections"][cid] = {"name": label(config), "config": config}
        activate(data, cid)
    return data, dropped


def credential(config: dict) -> dict:
    prov = providers.get(config.get("provider") or providers.RESPONSES)
    if prov.name == providers.COPILOT:
        from freehand.runtime import copilot
        return {"source": "sign-in" if copilot.ready() else "", "variable": "COPILOT_GITHUB_TOKEN",
                "ready": copilot.ready(), "saved": False}
    if prov.name == providers.CLAUDE:                       # Claude Code's own sign-in, which shows when it starts
        ready = session.credentials_problem(config) is None
        return {"source": "sign-in" if ready else "", "variable": "", "ready": ready, "saved": False}
    mode = config.get("auth") or "auto"
    if mode == "google":                                    # Vertex AI: the Google Cloud sign-in, never a saved key
        ready = auth.google_problem() is None
        return {"source": "sign-in" if ready else "", "variable": "", "ready": ready, "saved": False}
    env = (config.get("gateway") or {}).get("api_key_env") or providers.key_env(config, prov) or ""
    source = ""
    if mode == "none":
        source = "none"
    else:
        from freehand.runtime.agent import plan_signs
        if plan_signs(config):
            source = "sign-in" if auth.Store().has_login() else ""
        elif os.environ.get(env):
            source = "environment"
        elif auth.Store().api_keys().get(env):
            source = "saved"
    return {"source": source, "variable": env, "ready": bool(source),
            "saved": bool(auth.Store().api_keys().get(env))}


def service_preset(name: str, spec: dict) -> dict:
    """A built-in service as the page offers it. An address that leaves places open ("{region}") comes with them,
    their patterns and the template, filled in with what is known so far; the page asks for the rest and fills the
    template itself (validate() refuses an address left open)."""
    config = {k: v for k, v in spec.items() if k not in ("label", "region", "deployment")}
    try:
        config.update(session.service_settings(name))
    except ValueError:                                  # an Azure resource: only the person knows its name
        pass
    places = {place: {"value": value, "pattern": session.PLACES[place][0].pattern, "what": session.PLACES[place][1]}
              for place, value in session.service_places(name).items()}
    return {"id": name, "name": spec["label"], "config": {**config, "auth": spec.get("auth", "api_key")},
            **({"places": places, "address": spec["api_base"]} if places else {}),
            **({"deployment": True} if spec.get("deployment") else {}),
            **({"signin": auth.google_problem() or ""} if spec.get("auth") == "google" else {})}


def overview() -> dict:
    data = materialize(session.read_settings())
    presets = [service_preset(name, spec) for name, spec in session.SERVICES.items()]
    items = [{"id": cid, "name": p["name"], "config": p["config"], "credential": credential(p["config"]),
              "default_model": session.DEFAULT_MODELS.get(p["config"].get("provider") or providers.RESPONSES),
              "models": p.get("models") if isinstance(p.get("models"), list) else None}
             for cid, p in data["connections"].items()]
    presets[:0] = [
        {"id": "custom", "name": "Custom compatible service", "config": {"provider": providers.CHAT,
         "auth": "api_key"}},
        {"id": "copilot", "name": "GitHub Copilot", "config": {"provider": providers.COPILOT, "auth": "auto"}},
        {"id": "claude", "name": "Claude subscription", "installed": claude.find_program() is not None,
         "config": {"provider": providers.CLAUDE, "auth": "auto"}},
        {"id": "chatgpt", "name": "ChatGPT sign-in", "config": {"provider": providers.RESPONSES,
         "auth": "chatgpt"}},
        {"id": "ollama", "name": "Ollama (local)", "config": {"provider": providers.CHAT,
         "api_base": "http://localhost:11434/v1", "auth": "none"}},
        {"id": "lmstudio", "name": "LM Studio (local)", "config": {"provider": providers.CHAT,
         "api_base": "http://localhost:1234/v1", "auth": "none"}},
    ]
    return {"active": data["active_connection"], "items": items, "presets": presets,
            "claude_api_settings": data.get("claude_api_settings") is True}


def validate(config: Any) -> dict:
    require(isinstance(config, dict) and set(config) <= set(session.CONNECTION_SETTINGS),
            "Unknown connection setting.")
    require(len(json.dumps(config)) <= 100_000, "Connection is too large.")
    validate_advanced(config)
    config = {k: deepcopy(v) for k, v in config.items() if v is not None}
    config.setdefault("provider", providers.RESPONSES)
    require(config.get("auth") != "none" or config["provider"] != providers.ANTHROPIC,
            "Anthropic Messages currently requires an API key; use an API-key connection.")
    if config["provider"] == providers.COPILOT:
        require(config.get("auth") in (None, "auto") and not config.get("gateway")
                and not config.get("request_extra") and not config.get("max_output_tokens")
                and (config.get("api_base") or providers.Copilot.api_base)
                .rstrip("/") == providers.Copilot.api_base, "Copilot uses the official SDK sign-in, not a custom API.")
    if config["provider"] == providers.CLAUDE:
        problem = providers.Claude.check_settings(config)
        require(not problem, problem)
        config.pop("api_key_env", None)                     # nothing would use it
    if config.get("auth") == "google":
        require(config["provider"] in (providers.CHAT, providers.ANTHROPIC) and not config.get("gateway"),
                "The Google Cloud sign-in is for Vertex AI's Chat Completions or Claude.")
        require(config["provider"] != providers.ANTHROPIC or providers.VERTEX.fullmatch(str(config.get("api_base"))),
                "Claude on Vertex AI is reached at https://aiplatform.googleapis.com/v1/projects/<project>/locations/"
                "<location>.")
    if config.get("auth") == "chatgpt":
        require(config["provider"] == providers.RESPONSES and not config.get("gateway")
                and (config.get("api_base") or "https://api.openai.com/v1").rstrip("/")
                == "https://api.openai.com/v1", "ChatGPT sign-in requires the official OpenAI Responses endpoint.")
    if config.get("api_base"):
        require("{" not in str(config["api_base"]), "Fill in the region, resource or project in the service's address.")
        config["api_base"] = endpoint(config["api_base"])
    return config


def clean_models(models: Any) -> list[str]:
    """The model list a connection saves: nonempty IDs without control characters, de-duplicated in order,
    within the same bounds as the rest of a connection. The error names the limit and the offending count."""
    require(isinstance(models, list), "models is a list of model IDs.")
    clean = []
    seen: set[str] = set()
    for name in models:
        require(isinstance(name, str), "models is a list of model IDs.")
        name = name.strip()
        if not name:
            continue
        require(len(name) <= 1000, f"Each model ID is 1-1000 characters (got {len(name)}).")
        require(not any(ord(c) < 32 or ord(c) == 127 for c in name),
                "Each model ID must be a single line without control characters.")
        if name not in seen:
            seen.add(name)
            clean.append(name)
    require(len(clean) <= 1000, f"models is a list of up to 1000 model IDs (got {len(clean)}).")
    require(len(json.dumps(clean)) <= 100_000,
            f"models is a list whose JSON is up to 100000 characters (got {len(json.dumps(clean))}).")
    return clean


def saved_models(cfg: dict) -> list[str] | None:
    """The model list saved for the connection a config names, when the profile still describes the same
    service: an old session whose profile's endpoint was edited keeps discovering, as does a config without
    a connection or with a gateway that changed."""
    profiles = session.load_settings().get("connections")
    profile = profiles.get(cfg.get("connection_id")) if isinstance(profiles, dict) else None
    models = _saved_list(profile)
    if models is None:
        return None
    config = profile.get("config") if isinstance(profile, dict) else None
    return models if isinstance(config, dict) and _same_service(cfg, config) else None


def _saved_list(profile: Any) -> list[str] | None:
    models = profile.get("models") if isinstance(profile, dict) else None
    if not isinstance(models, list) or not models or not all(isinstance(m, str) and m for m in models):
        return None
    return list(models)


def _same_service(cfg: dict, config: dict) -> bool:
    if cfg.get("gateway") or config.get("gateway"):
        return cfg.get("gateway") == config.get("gateway")
    return identity(cfg) == identity(config)


def _saved(settings: dict) -> dict:
    """Settings to read the saved connections from: with the default one among them, without the damaged ones."""
    profiles = settings.get("connections")
    sound = {cid: p for cid, p in (profiles if isinstance(profiles, dict) else {}).items()
             if isinstance(p, dict) and isinstance(p.get("name"), str) and isinstance(p.get("config"), dict)
             and (p["config"].get("provider") or providers.RESPONSES) in list(providers.PROVIDERS)}
    return materialize({**settings, "connections": sound})


def _usable(config: dict) -> bool:
    """Whether requests can be signed, as far as is known here: an address that names no key may need none. A variable
    that Freehand named itself (mutate) says nothing about that, unless a key was asked for."""
    gw = config.get("gateway")
    if credential(config)["ready"]:
        return True
    env = str((gw or config).get("api_key_env") or "")
    named = env and not (env.startswith("FREEHAND_CONNECTION_") and (config.get("auth") or "auto") == "auto")
    return not named and (bool(gw) or not session.credentials_problem(config))


def other_models(cfg: dict, settings: dict | None = None) -> list[tuple[str, str, str]]:
    """What the other saved connections offer a session with this config, as (model, connection ID, its name): their
    saved lists, or the configured model of one without a list. Nothing is fetched; a damaged entry is left out, and so
    is a service nobody has signed in to."""
    try:
        data = _saved(session.load_settings() if settings is None else settings)
    except ValueError:
        return []
    found = []
    for cid, profile in data["connections"].items():
        config = profile["config"]
        try:
            if cid == cfg.get("connection_id") and _same_service(cfg, config):
                continue
            if not _usable(config):
                continue
            model = config.get("model") or session.DEFAULT_MODELS.get(config.get("provider") or providers.RESPONSES)
        except (ValueError, TypeError, AttributeError):     # settings of a kind this version does not know
            continue
        names = _saved_list(profile) or ([model] if isinstance(model, str) and model else [])
        found += [(name, cid, profile["name"]) for name in names]
    return found


def offered(cfg: dict, own: list[str]) -> list[tuple[str, str | None, str]]:
    """What a session can switch to, each name once: *own*, the models of the connection it is on (ID None), then the
    other connections'. A name both have is the session's own connection's."""
    rows: dict[str, tuple[str, str | None, str]] = {name: (name, None, "") for name in own}
    for row in other_models(cfg):
        rows.setdefault(row[0], row)
    return list(rows.values())


def _on(settings: dict, cid: str, model: str) -> dict:
    """*settings* as they would be with *model* on connection *cid* as the default; nothing is saved."""
    data = _saved(settings)
    activate(data, cid)
    data["model"] = model
    return data


def settings_for_model(settings: dict, model: str, cwd: Path) -> dict:
    """The settings a new session with `--model` *model* starts from. A model that the default connection does not
    offer but another one does runs there: sent to the default one, it would only fail."""
    if not isinstance(settings.get("connections"), dict) or model == settings.get("model"):
        return settings
    cfg = session.new_config(cwd, interactive=True, settings=settings)
    cid = next((cid for name, cid, _ in other_models(cfg, settings) if name == model), None)
    if cid is None:
        return settings
    if saved_models(cfg) is None and session.credentials_problem(cfg):
        return _on(settings, cid, model)                # nobody has signed in to the default one
    from freehand import ui
    try:
        own = ui.offered_models(cfg)
    except Exception:  # noqa: BLE001  (not signed in, no network)
        own = []
    if not own or model in own:                         # what it offers is not known, or it has the model, too
        return settings
    return _on(settings, cid, model)


def mutate(request: dict) -> dict:
    operation = request.get("operation", "save")
    require(operation in ("save", "activate", "delete", "models"), "Unknown connection operation.")
    for flag in ("default", "remove_key", "confirm"):
        require(flag not in request or type(request[flag]) is bool, f"{flag} must be true or false.")
    cid = request.get("id")
    require(cid is None or isinstance(cid, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", cid),
            "Invalid connection ID.")
    config = validate(request.get("config")) if operation == "save" else None
    if operation == "save":
        name = request.get("name")
        require(isinstance(name, str) and 0 < len(name.strip()) <= 80, "Name the connection (1–80 characters).")
        key = request.get("key")
        require(key is None or isinstance(key, str) and 0 < len(key.strip()) <= 20000, "Invalid API key.")
        require(not (key or request.get("remove_key")) or config["provider"] != providers.COPILOT,
                "Use GitHub Copilot sign-in instead of saving an API key.")
        require(not (key or request.get("remove_key")) or config["provider"] != providers.CLAUDE,
                "Claude Code signs in by itself: run `claude` in a terminal instead of saving an API key.")
        require(not (key and request.get("remove_key")), "Choose either replacing or removing the key.")
    models = clean_models(request.get("models")) if operation == "models" else None
    if operation == "models":
        require(cid is not None, "Choose a connection.")
    check_required = False
    with session._settings_lock():
        data = materialize(session.read_settings())
        profiles = data["connections"]
        if cid:
            require(cid in profiles, "Connection not found.", 404)
        if operation == "save":
            if cid == data["active_connection"] or request.get("default") is True:
                require(config.get("model") or session.DEFAULT_MODELS.get(config["provider"]),
                        "Choose a default model before using this connection for new conversations.")
            require(cid or len(profiles) < 100, "At most 100 connections may be saved.")
            cid = cid or uuid.uuid4().hex[:12]
            # Custom connections get isolated credentials unless the person explicitly shares a variable (and those
            # signed by a sign-in, Copilot's, Claude Code's or Google's, take none).
            if (not config.get("api_key_env") and not config.get("gateway") and cid != "current"
                    and config["provider"] not in (providers.COPILOT, providers.CLAUDE)
                    and config.get("auth") != "google"):
                config["api_key_env"] = f"FREEHAND_CONNECTION_{cid.upper()}_API_KEY"
            previous = profiles.get(cid)
            check_required = (previous is None or identity(previous["config"]) != identity(config)
                              or bool(key) or request.get("remove_key", False))
            if key or request.get("remove_key"):
                env = (config.get("gateway") or {}).get("api_key_env")
                env = env or providers.key_env(config, providers.get(config["provider"]))
                # never under the provider's own name for another address: that would replace the provider's key
                require(env, "Name the environment variable that holds the key for this address.")
                auth.Store().set_api_key(env, key.strip() if key else None)
            if cid == data["active_connection"]:
                for setting in session.CONNECTION_SETTINGS:
                    data.pop(setting, None)
                data.update(deepcopy(config))
            profile = {"name": name.strip(), "config": config}
            # a rename or model save keeps a saved list; any other hand-edited value is dropped here
            if previous and isinstance(previous.get("models"), list) and previous["models"]:
                profile["models"] = list(previous["models"])
            profiles[cid] = profile
            if request.get("default") is True:
                activate(data, cid)
        elif operation == "activate":
            require(cid is not None, "Choose a connection.")
            config = profiles[cid]["config"]
            if request.get("model") is not None:
                # A pick from the grouped picker for a connection without a default model: only the model is
                # set on the stored profile, never a config snapshot from the client (edits made elsewhere survive).
                models = clean_models([request["model"]])
                require(bool(models), "Choose a model (1–1000 characters).")
                config = deepcopy(config)
                config["model"] = models[0]
                profiles[cid]["config"] = config
            require(config.get("model") or session.DEFAULT_MODELS.get(config.get("provider") or providers.RESPONSES),
                    "Choose a default model before using this connection for new conversations.")
            activate(data, cid)
        elif operation == "models":
            # Saving none removes the key: with a list and without one are the only two states.
            if models:
                profiles[cid]["models"] = models
            else:
                profiles[cid].pop("models", None)
        else:
            require(cid is not None and cid != data["active_connection"],
                    "Choose another default connection before deleting this one.", 409)
            require(request.get("confirm") is True, "Confirm connection removal.")
            del profiles[cid]
        # Removing a connection never removes a shared key or changes existing sessions.
        try:
            session.write_settings(data)
        except OSError:
            require(False, "Could not save the connection. A submitted credential change may already be saved; "
                    "check disk permissions and try again.", 500)
    return {"id": cid, "ok": True, "check_required": check_required}


def picker_config(cid: str | None, cwd: Path) -> dict:
    """The config a new session would get were *cid* active: the models route answers what a saved connection's
    picker shows without activating it. The active connection's gateway and overrides must not leak into it."""
    data = materialize(session.read_settings())
    require(isinstance(cid, str) and cid in data["connections"], "Connection not found.", 404)
    config = data["connections"][cid]["config"]
    cfg = session.new_config(cwd, interactive=True, overrides={"provider": config.get("provider")
                                                              or providers.RESPONSES})
    # Do not let the active connection's gateway or model overrides leak into the selected connection.
    for key in (*session.CONNECTION_SETTINGS, "accounts", "model_defaults", "connection_id"):
        cfg.pop(key, None)
    prov = providers.get(config.get("provider") or providers.RESPONSES)
    cfg.update(provider=prov.name, api_base=prov.api_base, api_key_env=None, auth="auto", gateway=None)
    cfg.update(config)
    cfg["api_key_env"] = providers.key_env(cfg, prov)       # the provider's own key only at the provider's own address
    # A profile without an explicit model runs the provider's default (new_config sets it); current answers it.
    cfg.setdefault("model", session.DEFAULT_MODELS.get(prov.name))
    gw = config.get("gateway")
    if gw:
        cfg.update(session.gateway_route(str(config.get("model") or session.DEFAULT_MODEL), gw))
    cfg["connection_id"] = cid
    return cfg


def session_route(cid: Any, model: Any, cwd: Path, effort: Any = None) -> tuple[dict, list[str]]:
    """What moves a running session to saved connection *cid* with *model*: the settings a new session there would
    get, and the connection settings to drop because that connection does not set them. The session keeps its
    reasoning *effort* where the model takes it."""
    cfg = picker_config(cid, cwd)
    profile = materialize(session.read_settings())["connections"][cid]
    names = clean_models([model])
    require(bool(names), "Choose a model (1–1000 characters).")
    # A compatible endpoint may run without a key; every other service fails its first call when not signed in.
    require(cfg.get("provider") == providers.CHAT or _usable(profile["config"]),
            f"Sign in to {profile['name']} in Settings before using its models.", 409)
    cfg["model"] = names[0]
    if cfg.get("gateway"):
        cfg.update(session.gateway_route(names[0], cfg["gateway"]))
    cfg["model_defaults"] = {k: cfg.get(k) for k in ("reasoning_effort", "context_window", "max_output_tokens",
                                                     "image_max_bytes", "request_extra", "service_tier")}
    if effort and not cfg.get("model_options"):
        cfg["reasoning_effort"] = effort
    cfg.update(session.model_changes(cfg, names[0]))
    # Persistent, say, is one service's mode: what the session had becomes the nearest level this model takes.
    cfg["reasoning_effort"] = session.fit_effort(cfg.get("reasoning_effort"), session.model_efforts(cfg, names[0]))
    keys = (*session.CONNECTION_SETTINGS, "accounts", "model_defaults", "connection_id")
    return {k: cfg[k] for k in keys if cfg.get(k) is not None}, [k for k in keys if cfg.get(k) is None]


def prepare_move(cfg: dict, cid: Any, model: Any) -> tuple[dict, list[str]]:
    """The session_route of an open session with config *cfg*, or a ValueError when requests would fail there."""
    changes, removed = session_route(cid, model, Path(cfg.get("workdir") or "."), cfg.get("reasoning_effort"))
    if changes["provider"] == providers.CLAUDE:
        problem = providers.Claude.check_settings({**cfg, **changes})
        require(not problem, problem)
        if cfg.get("provider") != providers.CLAUDE:
            try:
                claude.describe(cfg.get("claude_api_settings") is True)     # only it knows whether it is signed in
            except claude.ClaudeError as exc:
                raise WorkbenchError(str(exc)) from None
    return changes, removed


def move(agent: Any, cid: Any, model: Any) -> bool:
    """Between turns, continue an open session on *model* of saved connection *cid*. Another API format converts the
    transcript, as a gateway's /model switch does. Returns whether it was converted."""
    changes, removed = prepare_move(agent.cfg, cid, model)
    settings = {k: v for k, v in changes.items() if k not in ("model", "provider")}
    with agent.between_turns():
        before, converted = agent.cfg.get("connection_id"), changes["provider"] != agent.provider.name
        agent.switch_api(changes["model"], changes["provider"], removed=removed, **settings)
        agent.journal("connection_switch", model=changes["model"], before=before, after=cid)
    return converted


def models(request: dict, cwd: Path) -> dict:
    from freehand import ui
    cfg = picker_config(request.get("id"), cwd)
    try:
        names = ui.list_models(cfg)
        cache = session.models_cache().get("models") or {}
        return {"models": names, "current": cfg.get("model"),
                "metadata": {name: session.model_metadata(name, cache=cache) for name in names}}
    except Exception as exc:
        code, message = discovery_error(exc)
        raise WorkbenchError(message, 502, code="discovery_" + code) from None


class DiscoveryGuidance(LookupError):
    """Freehand's own model-discovery advice, rather than an untrusted service error."""

    kind = "credentials"


class ClaudeGuidance(DiscoveryGuidance):
    """Why Claude Code cannot be used, and what to do about it (a ClaudeError, which never names the account)."""

    kind = "claude"


def discovery_error(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, DiscoveryGuidance):
        return exc.kind, str(exc)
    # Only known categories and numeric status codes leave the server: third-party text can contain credentials.
    status = exc.code if isinstance(exc, urllib.error.HTTPError) else getattr(exc, "status_code", None)
    if type(status) is int:
        if status == 401:
            return "unauthorized", "Authentication failed (HTTP 401). Check the API key or sign in again."
        if status == 403:
            return "forbidden", "Access denied (HTTP 403). Check this credential's permissions."
        if status in (404, 405):
            return "unsupported", (f"Model list endpoint not found or unsupported (HTTP {status}). "
                                   "Check the address; a model ID can still be entered manually.")
        if status in (408, 504):
            return "timeout", "Connection check timed out. Try again later."
        return "http", f"The service could not list models (HTTP {status}). Try again later."
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, TimeoutError) or type(reason).__name__ == "APITimeoutError":
        return "timeout", "Connection check timed out. Try again later."
    if isinstance(exc, (auth.NeedLogin, LookupError)):
        return "credentials", "Credentials are unavailable. Check the key variable or sign in again."
    if isinstance(exc, auth.AuthError):
        return "signin", "Could not refresh the sign-in. Check the network or sign in again."
    if isinstance(exc, (urllib.error.URLError, ConnectionError, OSError)) or type(exc).__name__ == "APIConnectionError":
        return "network", "Could not reach the service. Check the address, network and TLS certificates."
    return "unknown", ("Could not load models. This service may not support model discovery; "
                       "a model ID can still be entered manually.")
