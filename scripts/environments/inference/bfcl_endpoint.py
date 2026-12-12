#!/usr/bin/env python
"""BFCL's command line on one model behind an OpenAI-compatible endpoint, in function-calling mode.

BFCL reads models from its own registry. This adds ``<served name>-FC``, asked through chat completions with native
``tools`` at ``OPENAI_BASE_URL`` with ``OPENAI_API_KEY``, then runs ``bfcl`` with the remaining arguments:

    OPENAI_BASE_URL=<url>/v1 OPENAI_API_KEY=<key> BFCL_PROJECT_ROOT=<out> \\
        python scripts/environments/inference/bfcl_endpoint.py <served name> generate --test-category non_live
"""

import sys

from bfcl_eval.__main__ import cli
from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler


def main() -> None:
    served, *bfcl_args = sys.argv[1:]
    name = f"{served}-FC"
    MODEL_CONFIG_MAPPING[name] = ModelConfig(
        model_name=served,
        display_name=name,
        url="",
        org="",
        license="",
        model_handler=OpenAICompletionsHandler,
        input_price=None,
        output_price=None,
        is_fc_model=True,
        underscore_to_dot=True,
    )
    cli(args=[*bfcl_args, "--model", name])


if __name__ == "__main__":
    main()
