import os 
from langchain_core .embeddings import Embeddings 
from config .settings import DEFAULT_EMBEDDING_PROVIDER ,logger 

class LocalTransformersEmbeddings (Embeddings ):
    """Mean-pooled, normalized embeddings via transformers+torch (no sentence-transformers/sklearn)."""

    def __init__ (self ,model_name :str ,batch_size :int =32 ):
        import torch
        from transformers import AutoTokenizer ,AutoModel
        self ._torch =torch
        self .batch_size =batch_size
        try :
            # Prefer the local cache: avoids slow network retries on every start.
            self .tokenizer =AutoTokenizer .from_pretrained (model_name ,local_files_only =True )
            self .model =AutoModel .from_pretrained (model_name ,local_files_only =True ).eval ()
        except Exception :
            self .tokenizer =AutoTokenizer .from_pretrained (model_name )
            self .model =AutoModel .from_pretrained (model_name ).eval ()

    def _embed (self ,texts ):
        torch =self ._torch
        out =[]
        for i in range (0 ,len (texts ),self .batch_size ):
            batch =self .tokenizer (texts [i :i +self .batch_size ],padding =True ,truncation =True ,max_length =256 ,return_tensors ="pt")
            with torch .no_grad ():
                hidden =self .model (**batch ).last_hidden_state
            mask =batch ["attention_mask"].unsqueeze (-1 ).to (hidden .dtype )
            pooled =(hidden *mask ).sum (1 )/mask .sum (1 ).clamp (min =1e-9 )
            pooled =torch .nn .functional .normalize (pooled ,p =2 ,dim =1 )
            out .extend (pooled .tolist ())
        return out

    def embed_documents (self ,texts ):
        return self ._embed (list (texts ))

    def embed_query (self ,text ):
        return self ._embed ([text ])[0 ]


_LOCAL_CACHE ={}

def _get_local_embeddings (model_name :str ):
    """Load the local model once and reuse it."""
    if model_name not in _LOCAL_CACHE :
        _LOCAL_CACHE [model_name ]=LocalTransformersEmbeddings (model_name )
    return _LOCAL_CACHE [model_name ]

def get_embedding_model (provider :str =None ,**kwargs )->Embeddings :
    """
    Factory function to initialize and return an embedding model.
    Falls back gracefully to local HuggingFace embeddings if API keys are missing.
    """
    provider =(provider or DEFAULT_EMBEDDING_PROVIDER ).lower ()

    logger .info (f"Initializing embedding model provider: '{provider }'")

    if provider =="openai":
        api_key =os .getenv ("OPENAI_API_KEY")
        if api_key :
            from langchain_openai import OpenAIEmbeddings 

            model =kwargs .get ("model","text-embedding-3-small")
            return OpenAIEmbeddings (openai_api_key =api_key ,model =model ,**kwargs )
        else :
            logger .warning (
            "OPENAI_API_KEY not found in environment. "
            "Falling back to local HuggingFace embeddings (all-MiniLM-L6-v2)..."
            )
            provider ="huggingface"

    if provider =="huggingface":
        try :
            model_name =kwargs .get ("model_name","sentence-transformers/all-MiniLM-L6-v2")
            logger .info (f"Loading local transformers embedding model: {model_name }")
            return _get_local_embeddings (model_name )
        except Exception as e :
            logger .error (f"Failed to load HuggingFaceEmbeddings: {e }")
            raise e 

    elif provider =="ollama":
        try :
            from langchain_community .embeddings import OllamaEmbeddings 
            model_name =kwargs .get ("model_name","llama3")
            base_url =os .getenv ("OLLAMA_BASE_URL","http://localhost:11434")
            logger .info (f"Loading OllamaEmbeddings model: {model_name } from {base_url }")
            return OllamaEmbeddings (model =model_name ,base_url =base_url ,**kwargs )
        except Exception as e :
            logger .error (f"Failed to load OllamaEmbeddings: {e }")
            raise e 

    else :
        raise ValueError (
        f"Unsupported embedding provider '{provider }'. "
        f"Please choose from: openai, huggingface, ollama."
        )
