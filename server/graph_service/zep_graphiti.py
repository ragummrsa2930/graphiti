import logging
import os
from typing import Annotated

from fastapi import Depends, HTTPException
from graphiti_core import Graphiti  # type: ignore
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.driver.driver import GraphDriver
from graphiti_core.edges import EntityEdge  # type: ignore
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.errors import EdgeNotFoundError, GroupsEdgesNotFoundError, NodeNotFoundError
from graphiti_core.llm_client import LLMClient  # type: ignore
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_client import OpenAIClient
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.nodes import EntityNode, EpisodicNode  # type: ignore

# Conditional import for FalkorDB
try:
    from graphiti_core.driver.falkordb_driver import FalkorDriver

    FALKORDB_AVAILABLE = True
except ImportError:
    FALKORDB_AVAILABLE = False

from graph_service.config import Settings, ZepEnvDep
from graph_service.dto import FactResult

logger = logging.getLogger(__name__)


def create_llm_client(settings: Settings) -> LLMClient:
    """
    Create LLM client based on provider configuration.

    Args:
        settings: Application settings

    Returns:
        Configured LLM client
    """
    provider = settings.llm_provider.lower()

    if provider == 'ollama':
        # Use OpenAIGenericClient for Ollama (OpenAI-compatible API)
        llm_config = LLMConfig(
            api_key=settings.openai_api_key or 'ollama',  # Placeholder key
            model=settings.model_name or 'llama2:latest',
            small_model=settings.small_model_name or settings.model_name or 'llama2:latest',
            base_url=settings.openai_base_url or 'http://localhost:11434/v1',
        )
        logger.info(f'Initializing Ollama LLM client with model: {llm_config.model}')
        base_client = OpenAIGenericClient(config=llm_config)
        return base_client

    elif provider == 'openai':
        # Standard OpenAI client
        llm_config = LLMConfig(
            api_key=settings.openai_api_key,
            model=settings.model_name or 'gpt-4o-mini',
            small_model=settings.small_model_name or 'gpt-4o-mini',
            base_url=settings.openai_base_url,
        )
        logger.info(f'Initializing OpenAI LLM client with model: {llm_config.model}')
        return OpenAIClient(config=llm_config)

    else:
        # Default to OpenAI
        logger.warning(f'Unknown provider: {provider}, defaulting to OpenAI')
        llm_config = LLMConfig(
            api_key=settings.openai_api_key,
            model=settings.model_name or 'gpt-4o-mini',
            small_model=settings.small_model_name or 'gpt-4o-mini',
        )
        return OpenAIClient(config=llm_config)


def create_graph_driver(settings: Settings) -> GraphDriver:
    """
    Create graph driver based on database backend configuration.

    Args:
        settings: Application settings

    Returns:
        Configured graph driver
    """
    backend = settings.db_backend.lower()


    if backend == 'falkordb':
        if not FALKORDB_AVAILABLE:
            raise ImportError(
                'FalkorDB driver not available. Install with: pip install graphiti-core[falkordb]'
            )

        host = settings.falkordb_host or 'localhost'
        port = settings.falkordb_port
        database = settings.falkordb_database

        logger.info(f'Initializing FalkorDB driver: {host}:{port}/{database}')
        return FalkorDriver(host=host, port=port, database=database)

    else:
        # Default to Neo4j
        logger.info(f'Initializing Neo4j driver: {settings.neo4j_uri}')
        from graphiti_core.driver.neo4j_driver import Neo4jDriver

        return Neo4jDriver(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)


def create_embedder(settings: Settings) -> EmbedderClient:
    """
    Create embedder client based on provider configuration.

    Args:
        settings: Application settings

    Returns:
        Configured embedder client
    """
    provider = settings.llm_provider.lower()

    if provider == 'ollama':
        # Use OpenAI-compatible embedder for Ollama
        embedder_config = OpenAIEmbedderConfig(
            api_key=settings.openai_api_key or 'ollama',
            embedding_model=settings.embedding_model_name or 'nomic-embed-text',
            embedding_dim=settings.embedding_dim or 768,  # nomic-embed-text uses 768 dims
            base_url=settings.openai_base_url or 'http://localhost:11434/v1',
        )
        logger.info(f'Initializing Ollama embedder with model: {embedder_config.embedding_model}')
        base_embedder = OpenAIEmbedder(config=embedder_config)
        # Wrap with input sanitization to prevent 400 errors from invalid characters
        return base_embedder

    else:
        # Default to OpenAI embedder
        embedder_config = OpenAIEmbedderConfig(
            api_key=settings.openai_api_key,
            embedding_model=settings.embedding_model_name or 'text-embedding-3-small',
            embedding_dim=settings.embedding_dim or 1536,
            base_url=settings.openai_base_url,
        )
        logger.info(f'Initializing OpenAI embedder with model: {embedder_config.embedding_model}')
        base_embedder = OpenAIEmbedder(config=embedder_config)
        return base_embedder


class ZepGraphiti(Graphiti):
    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
        llm_client: LLMClient | None = None,
        embedder: EmbedderClient | None = None,
        graph_driver: GraphDriver | None = None,
    ):
        super().__init__(uri, user, password, llm_client, embedder, graph_driver=graph_driver)

    async def save_entity_node(self, name: str, uuid: str, group_id: str, summary: str = ''):
        new_node = EntityNode(
            name=name,
            uuid=uuid,
            group_id=group_id,
            summary=summary,
        )
        await new_node.generate_name_embedding(self.embedder)
        await new_node.save(self.driver)
        return new_node

    async def get_entity_edge(self, uuid: str):
        try:
            edge = await EntityEdge.get_by_uuid(self.driver, uuid)
            return edge
        except EdgeNotFoundError as e:
            raise HTTPException(status_code=404, detail=e.message) from e

    async def delete_group(self, group_id: str):
        try:
            edges = await EntityEdge.get_by_group_ids(self.driver, [group_id])
        except GroupsEdgesNotFoundError:
            logger.warning(f'No edges found for group {group_id}')
            edges = []

        nodes = await EntityNode.get_by_group_ids(self.driver, [group_id])

        episodes = await EpisodicNode.get_by_group_ids(self.driver, [group_id])

        for edge in edges:
            await edge.delete(self.driver)

        for node in nodes:
            await node.delete(self.driver)

        for episode in episodes:
            await episode.delete(self.driver)

    async def delete_entity_edge(self, uuid: str):
        try:
            edge = await EntityEdge.get_by_uuid(self.driver, uuid)
            await edge.delete(self.driver)
        except EdgeNotFoundError as e:
            raise HTTPException(status_code=404, detail=e.message) from e

    async def delete_episodic_node(self, uuid: str):
        try:
            episode = await EpisodicNode.get_by_uuid(self.driver, uuid)
            await episode.delete(self.driver)
        except NodeNotFoundError as e:
            raise HTTPException(status_code=404, detail=e.message) from e


async def get_graphiti(settings: ZepEnvDep):
    """
    Dependency injection for Graphiti client.
    Creates client with appropriate LLM, embedder, and graph driver based on settings.
    """
    # Create LLM client, embedder, and graph driver based on provider
    llm_client = create_llm_client(settings)
    embedder = create_embedder(settings)
    graph_driver = create_graph_driver(settings)

    # Initialize Graphiti with custom clients
    client = ZepGraphiti(
        llm_client=llm_client,
        embedder=embedder,
        graph_driver=graph_driver,
    )

    # Set cross encoder (reranker) - pass the llm_client directly
    # client.cross_encoder = OpenAIRerankerClient(client=llm_client)

    logger.info(f'Graphiti client initialized with provider: {settings.llm_provider}')

    try:
        yield client
    finally:
        await client.close()


async def initialize_graphiti(settings: ZepEnvDep):
    """
    Initialize Graphiti database schema.
    Creates indices and constraints in the graph database.
    """
    # Create LLM client, embedder, and graph driver based on provider
    llm_client = create_llm_client(settings)
    embedder = create_embedder(settings)
    graph_driver = create_graph_driver(settings)

    # Initialize Graphiti with custom clients
    client = ZepGraphiti(
        llm_client=llm_client,
        embedder=embedder,
        graph_driver=graph_driver,
    )

    try:
        logger.info(
            f'Building Graphiti indices and constraints with provider: {settings.llm_provider}...'
        )
        await client.build_indices_and_constraints()
        logger.info('Graphiti initialization complete')
    finally:
        await client.close()


def get_fact_result_from_edge(edge: EntityEdge):
    return FactResult(
        uuid=edge.uuid,
        name=edge.name,
        fact=edge.fact,
        valid_at=edge.valid_at,
        invalid_at=edge.invalid_at,
        created_at=edge.created_at,
        expired_at=edge.expired_at,
    )


ZepGraphitiDep = Annotated[ZepGraphiti, Depends(get_graphiti)]
