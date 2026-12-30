"""Hardware-tuned llama.cpp launcher and zero-dependency HTTP/mock inference clients."""

from local_rl.llama_backend.client import (
    CompletionResult,
    LlamaClientProtocol,
    LlamaServerClient,
    MockLlamaClient,
)
from local_rl.llama_backend.launcher import (
    LlamaServerConfig,
    build_llama_server_command,
    build_recommended_server_config,
    find_llama_server_binary,
)

__all__ = [
    "CompletionResult",
    "LlamaClientProtocol",
    "LlamaServerClient",
    "LlamaServerConfig",
    "MockLlamaClient",
    "build_llama_server_command",
    "build_recommended_server_config",
    "find_llama_server_binary",
]
