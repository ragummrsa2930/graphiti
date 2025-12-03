"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import logging
import os
import sys

import pytest
from dotenv import load_dotenv
from openai import AsyncOpenAI

from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.graphiti import Graphiti
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_RRF
from graphiti_core.search.search_filters import ComparisonOperator, DateFilter, SearchFilters
from graphiti_core.search.search_helpers import search_results_to_context_string
from graphiti_core.utils.datetime_utils import utc_now
from tests.helpers_test import GraphProvider

# Load environment variables from .env file
load_dotenv()

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.integration
pytest_plugins = ('pytest_asyncio',)


def get_ollama_client():
    """Create an LLM client configured for Ollama."""
    # Read from environment or use defaults
    base_url = os.getenv('OPENAI_BASE_URL', 'http://localhost:11434/v1')
    model = os.getenv('MODEL_NAME', 'qwen2.5:7b')

    logger.info(f'Configuring Ollama LLM client: base_url={base_url}, model={model}')

    # Create AsyncOpenAI client with timeout
    openai_client = AsyncOpenAI(
        api_key='ollama',
        base_url=base_url,
        timeout=120.0,
    )

    config = LLMConfig(
        api_key='ollama',
        base_url=base_url,
        model=model,
        max_tokens=2048,
        temperature=0.1,
    )
    return OpenAIGenericClient(config=config, client=openai_client)


def get_ollama_embedder():
    """Create an embedder configured for Ollama."""
    # Read from environment or use defaults
    base_url = os.getenv('EMBED_URL', 'http://localhost:11434/v1')
    model = os.getenv('EMBEDDING_MODEL_NAME', 'nomic-embed-text')

    logger.info(f'Configuring Ollama embedder: base_url={base_url}, model={model}')

    config = OpenAIEmbedderConfig(
        api_key='ollama',
        base_url=base_url,
        embedding_model=model,
    )
    return OpenAIEmbedder(config=config)


def setup_logging():
    # Create a logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)  # Set the logging level to INFO

    # Create console handler and set level to INFO
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)

    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Add formatter to console handler
    console_handler.setFormatter(formatter)

    # Add console handler to logger
    logger.addHandler(console_handler)

    return logger


@pytest.mark.asyncio
async def test_graphiti_init(graph_driver):
    if graph_driver.provider == GraphProvider.FALKORDB:
        pytest.skip('Skipping as tests fail on Falkordb')

    logger = setup_logging()
    
    # Initialize Graphiti with Ollama clients
    llm_client = get_ollama_client()
    embedder = get_ollama_embedder()
    
    graphiti = Graphiti(
        graph_driver=graph_driver,
        llm_client=llm_client,
        embedder=embedder,
    )

    await graphiti.build_indices_and_constraints()

    search_filter = SearchFilters(
        node_labels=['Person', 'City'],
        created_at=[
            [DateFilter(date=None, comparison_operator=ComparisonOperator.is_null)],
            [DateFilter(date=utc_now(), comparison_operator=ComparisonOperator.less_than)],
            [DateFilter(date=None, comparison_operator=ComparisonOperator.is_not_null)],
        ],
    )

    results = await graphiti.search_(
        query='Who is Tania',
        search_filter=search_filter,
        config=COMBINED_HYBRID_SEARCH_RRF,  # Use RRF instead of cross-encoder for Ollama
    )

    pretty_results = search_results_to_context_string(results)
    logger.info(pretty_results)

    await graphiti.close()
