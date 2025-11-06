"""
Multi-workspace LightRAG FastAPI server
"""
from lightrag.api.config import global_args
from lightrag.api.lightrag_server import create_app
from fastapi import FastAPI, APIRouter, Depends, HTTPException
from lightrag.api.rag_factory import create_rag, LLMConfigCache, create_llm_model_func, create_llm_model_kwargs
import uvicorn
from dataclasses import asdict
import os
from lightrag.api.routers.document_routes import (
    DocumentManager,
    create_document_routes,
)

from lightrag.api.routers.query_routes import create_query_routes
from lightrag.api.routers.graph_routes import create_graph_routes
from typing import Annotated

sub_app = FastAPI()

app = create_app(global_args)

router = APIRouter(
    prefix='/teste',
    responses={404: {'description': 'Not found'}},
)


rag_instances = {}

def workspace_rag(workspace_name: str):
    return rag_instances[workspace_name]


sessionRAG = Depends(workspace_rag)
api_key = os.getenv("LIGHTRAG_API_KEY") or args.key

router_test = APIRouter(
    # prefix='/info'
)
def create_fake_router(sas):
    @router_test.get('/info/{workspace_name}')
    def get_test(sas: Annotated[dict,sas]):
        return sas.workspace
    
    return router_test

@router.post('/{workspace_name}')
def create_workspace(
    workspace_name,
    # sessionRAG
):
    args = global_args
    args.workspace = workspace_name
    if workspace_name not in rag_instances:
        # rag = {
        #     "name":workspace_name,
        # }

        config_cache = LLMConfigCache(global_args)
        rag, rerank_model_func = create_rag(
            global_args,
            config_cache,
            create_llm_model_func,
            create_llm_model_kwargs
        )
        rag_instances[workspace_name] = rag
        doc_manager = DocumentManager(global_args.input_dir, workspace=workspace_name)

        # # Include the existing LightRAG routes

    
        sub_app.include_router(create_document_routes(sessionRAG, doc_manager, api_key))
        sub_app.include_router(create_query_routes(sessionRAG, api_key, global_args.top_k))
        sub_app.include_router(create_graph_routes(sessionRAG, api_key))

        sub_app.include_router(create_fake_router(sessionRAG))
        return {"code":200}
    return {"code":201}


# sub_app.include_router(router_test)
sub_app.include_router(router)

app.mount(f"/workspace", sub_app)

if __name__ == "__main__":
    uvicorn.run(app=app, host=global_args.host, port=global_args.port)