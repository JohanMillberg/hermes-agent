"""Discord surface for ``ctx.register_private_input``: a slash command and/or a button that opens a
modal. Only the interaction's own user can submit, and the value goes from the modal submit straight
to the plugin's callback (``gateway/platforms/private_input.py``): it is never posted or logged.
"""
from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Any, Callable

from gateway.platforms.base import SendResult
from gateway.platforms.private_input import UNAVAILABLE, PendingPrivateInput
from plugins.platforms.discord.adapter_vault_code import drop_gateway_frames_containing

logger = logging.getLogger(__name__)

_INPUT_ID = "hermes_private_input_value"
drop_gateway_frames_containing(_INPUT_ID)


def _sdk() -> Any:
    """The adapter's discord.py, which may be installed only after import."""
    from plugins.platforms.discord import adapter
    return adapter.discord


class DiscordPrivateInputMixin:
    _evaluate_slash_authorization: Any
    _check_slash_authorization: Any
    _send_prompt: Any
    _build_slash_event: Any
    _canonicalize: Any
    _owner_transport_profile: Any
    gateway_runner: Any

    def _private_input_modal(self, discord, pending: PendingPrivateInput):
        adapter = self

        class PrivateInputModal(discord.ui.Modal):
            def __init__(self):
                super().__init__(title=pending.spec.title, timeout=pending.spec.ttl_seconds)
                self.value = discord.ui.TextInput(min_length=1, max_length=pending.spec.max_length,
                                                  custom_id=_INPUT_ID)
                self.add_item(discord.ui.Label(text=pending.spec.label, component=self.value))

            async def on_submit(self, interaction):
                await adapter._submit_private_input(interaction, pending, str(self.value.value or ""))

            async def on_error(self, interaction, error):
                logger.warning("private_input plugin=%s input=%s interaction failed: %s",
                               pending.spec.plugin_id, pending.spec.name, type(error).__name__)

        return PrivateInputModal()

    async def _refuse_private_input(self, interaction, pending: PendingPrivateInput) -> bool:
        """True after answering a click or submission that may not proceed."""
        if not self._evaluate_slash_authorization(interaction)[0]:
            refusal = UNAVAILABLE
        else:
            refusal = pending.refusal(interaction.user.id)
        if refusal is None:
            return False
        await interaction.response.send_message(refusal, ephemeral=True)
        return True

    async def _submit_private_input(self, interaction, pending: PendingPrivateInput, value: str) -> None:
        if await self._refuse_private_input(interaction, pending):
            return
        value = value.strip()
        if not value:
            await interaction.response.defer()
            return
        refusal = pending.claim(interaction.user.id)  # a concurrent submit may have won the await above
        if refusal is not None:
            await interaction.response.send_message(refusal, ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True, thinking=True)
        await interaction.followup.send(await pending.deliver(value), ephemeral=True)

    async def send_private_input_offer(self, chat_id: str, pending: PendingPrivateInput,
                                       metadata: dict | None = None) -> SendResult:
        """Post the button that opens *pending*'s form; only its bound user can use it."""
        discord = _sdk()
        adapter = self

        class PrivateInputView(discord.ui.View):
            def __init__(self):
                super().__init__(timeout=pending.spec.ttl_seconds)
                button = discord.ui.Button(label=pending.spec.button_label, style=discord.ButtonStyle.primary)
                button.callback = self.open_form
                self.add_item(button)

            async def open_form(self, interaction):
                if not await adapter._refuse_private_input(interaction, pending):
                    await interaction.response.send_modal(adapter._private_input_modal(discord, pending))

        def _build(_channel):
            view = PrivateInputView()
            content = pending.spec.description or pending.spec.title
            return {"content": f"<@{pending.user_id}> {content}", "view": view}, view
        return await self._send_prompt(chat_id, metadata, _build, fail_log="private input offer")

    def _register_private_input_commands(self, tree) -> None:
        """One slash command per ``command=True`` registration of the plugins of this profile and
        of the profiles routed through this bot."""
        discord = _sdk()
        specs: dict = {}
        for home in [None, *self._routed_profile_homes()]:
            for name, spec in list(_private_inputs(home).items()):
                if spec.command:
                    specs.setdefault(name, spec)
        taken = {command.name for command in tree.get_commands()}
        for name, spec in specs.items():
            if name in taken:
                logger.warning("private_input plugin=%s: /%s is already a command", spec.plugin_id, name)
                continue
            tree.add_command(discord.app_commands.Command(
                name=name, description=(spec.description or spec.title)[:100],
                callback=self._private_input_command(discord, name)))

    def _routed_profile_homes(self) -> list:
        """Homes of the served profiles that ``profile_routes`` reaches through this bot."""
        config = getattr(self.gateway_runner, "config", None)
        if config is None or not getattr(config, "multiplex_profiles", False):
            return []
        from gateway.run import _multiplex_profile_homes
        bot = self._owner_transport_profile()
        routed = {route.profile for route in config.profile_routes
                  if route.enabled and route.platform == "discord" and route.bot_profile == bot}
        return [home for profile, home in _multiplex_profile_homes(config) if profile in routed]

    def _private_input_command(self, discord, name: str):
        async def _open(interaction: discord.Interaction):
            if not await self._check_slash_authorization(interaction, f"/{name}"):
                return
            # Resolved per invocation: the invoker's route decides whose plugin receives the value.
            source = self._build_slash_event(interaction, f"/{name}").source
            identity = self._canonicalize(source)
            spec = None
            if not getattr(source, "profile_route_rejected", False):
                home = identity.runtime_home if identity is not None else None
                registry = _private_inputs(home)
                spec = registry.get(name)
            if spec is None or not spec.command:
                await interaction.response.send_message(UNAVAILABLE, ephemeral=True)
                return
            pending = PendingPrivateInput(registry, spec, interaction.user.id, home=home)
            await interaction.response.send_modal(self._private_input_modal(discord, pending))
        return _open


def _private_inputs(home) -> dict:
    """The live form registry of the profile at *home* (``None``: the current one)."""
    from gateway.run import _profile_runtime_scope
    from hermes_cli.plugins import discover_plugins, get_plugin_manager

    with _profile_runtime_scope(home) if home is not None else nullcontext():
        discover_plugins()  # idempotent; command registration may be the first to need plugins
        return get_plugin_manager()._private_inputs
