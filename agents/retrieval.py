from typing import Dict ,Any ,List 
from vector_store .hybrid_retriever import load_hybrid_retriever 
from config .settings import logger ,get_llm 

class RetrievalAgent :
    """
    Retrieval Agent responsible for pulling user query, running hybrid search,
    and returning top chunks to be stored in the graph state.
    """
    def __init__ (self ,top_k :int =8 ):
        self .top_k =top_k 

    def _rewrite_query (self ,query :str ,history :List [Dict [str ,Any ]])->str :
        """
        Rewrites the user's question into a keyword-rich search query that uses the
        document's own vocabulary (e.g. 'request 1' -> 'REQ-01 requirement 1'),
        resolving follow-up references using recent chat history. Falls back to the
        original query on any failure.
        """
        try :
            recent =""
            for msg in (history or [])[-4 :]:
                role ="User"if msg .get ("role")=="user"else "Assistant"
                recent +=f"{role }: {str (msg .get ('content',''))[:300 ]}\n"
            prompt =(
            "Rewrite the user's question as a short search query for finding it in a document collection.\n"
            "- Resolve pronouns/follow-ups using the recent conversation.\n"
            "- Add likely synonyms and identifier formats the document might use "
            "(e.g. 'request 1' -> 'REQ-01 requirement 1'; 'vision' -> 'vision goal purpose objective').\n"
            "- Keep it under 25 words. Output ONLY the query, nothing else.\n\n"
            f"Recent conversation:\n{recent or 'None'}\n"
            f"Question: {query }\nSearch query:"
            )
            rewritten =get_llm (temperature =0.0 ).invoke (prompt ).content .strip ().strip ('"')
            if rewritten and len (rewritten )<400 :
                logger .info (f"Retrieval Agent: Rewrote query -> '{rewritten }'")
                return rewritten 
        except Exception as e :
            logger .warning (f"Retrieval Agent: Query rewrite failed, using original. Reason: {e }")
        return query 

    def retrieve (self ,state :Dict [str ,Any ])->Dict [str ,Any ]:
        """
        Retrieval node execution function.
        """
        query =state .get ("query","")
        logger .info (f"Retrieval Agent: Searching for query: '{query }'")


        retriever =load_hybrid_retriever (top_k =self .top_k )
        if retriever is None :
            logger .warning ("Retrieval Agent: No hybrid retriever found on disk. Returning empty context.")
            return {"retrieved_chunks":[],"sources":[]}

        try :
            docs =retriever .invoke (query )
            search_query =self ._rewrite_query (query ,state .get ("history",[]))
            if search_query !=query :
                seen_ids ={d .metadata .get ("chunk_id")or d .page_content for d in docs }
                for d in retriever .invoke (search_query ):
                    key =d .metadata .get ("chunk_id")or d .page_content 
                    if key not in seen_ids :
                        seen_ids .add (key )
                        docs .append (d )
        except Exception as e :
            logger .error (f"Error executing hybrid retrieval: {e }")
            docs =[]


        serialized_chunks =[]
        sources =[]
        seen_sources =set ()

        for doc in docs :
            chunk_data ={
            "content":doc .page_content ,
            "metadata":doc .metadata 
            }
            serialized_chunks .append (chunk_data )


            source_name =doc .metadata .get ("source","Unknown")
            page_num =doc .metadata .get ("page",1 )
            source_key =f"{source_name }_page_{page_num }"

            if source_key not in seen_sources :
                seen_sources .add (source_key )
                sources .append ({
                "filename":source_name ,
                "page":page_num ,
                "snippet":doc .page_content [:200 ]+"..."
                })

        logger .info (f"Retrieval Agent: Retrieved {len (serialized_chunks )} grounded chunks.")
        return {
        "retrieved_chunks":serialized_chunks ,
        "sources":sources 
        }
