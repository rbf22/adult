"""Encoder registry for built-in and plugin encoders."""

from __future__ import annotations

from typing import Any

from axiom.encoders.protocol import EncoderProtocol


class EncoderRegistry:
    """Registry for encoder classes.

    Encoders can be registered via the ``@EncoderRegistry.register("name")`` decorator
    or discovered via Python entry points (``axiom.encoders`` group).
    """

    _encoders: dict[str, type[EncoderProtocol]] = {}

    @classmethod
    def register(cls, name: str) -> Any:
        """Decorator to register an encoder class."""

        def decorator(encoder_cls: type[EncoderProtocol]) -> type[EncoderProtocol]:
            cls._encoders[name] = encoder_cls
            return encoder_cls

        return decorator

    @classmethod
    def get(cls, name: str, **config: Any) -> EncoderProtocol:
        """Get an encoder instance by name.

        Args:
            name: Registered encoder name.
            **config: Encoder-specific configuration.

        Returns:
            An encoder instance.

        Raises:
            KeyError: If the encoder is not registered.
        """
        if name not in cls._encoders:
            # Try entry point discovery
            cls._discover_entry_points()
        if name not in cls._encoders:
            available = ", ".join(cls.available())
            raise KeyError(
                f"Encoder '{name}' not registered. Available: {available}"
            )
        encoder_cls = cls._encoders[name]
        return encoder_cls(**config)

    @classmethod
    def available(cls) -> list[str]:
        """List all registered encoder names."""
        cls._discover_entry_points()
        return sorted(cls._encoders.keys())

    @classmethod
    def _discover_entry_points(cls) -> None:
        """Discover encoders from Python entry points."""
        try:
            from importlib.metadata import entry_points

            eps = entry_points(group="axiom.encoders")
            for ep in eps:
                if ep.name not in cls._encoders:
                    try:
                        encoder_cls = ep.load()
                        cls._encoders[ep.name] = encoder_cls
                    except Exception:
                        pass
        except Exception:
            pass
