import requests
import json

from config import QUERY_API_BASE_URL, QUERY_API_PATH


def query_ticket_solution(ticket: str) -> str:
    """
    Call the query API: GET {base}/query?ticket=...
    Returns solution string.
    """
    url = f"{QUERY_API_BASE_URL.rstrip('/')}{QUERY_API_PATH}"
    
    import time
    for attempt in range(3):
        try:
            resp = requests.get(
                url,
                params={"ticket": ticket},
                timeout=30,
            )
            resp.raise_for_status()
            try:
                data = resp.json()
            except ValueError:
                return json.dumps({"answer": resp.text, "citations": [], "chunks": []})
            
            if isinstance(data, str):
                return json.dumps({"answer": data, "citations": [], "chunks": []})
                
            answer = data.get("answer", data.get("response", data.get("solution", str(data))))
            chunks = data.get("chunks", [])
            
            # Extract citations
            citations = []
            seen_sources = set()
            for chunk in chunks[:10]: # Look a bit deeper to find 5 unique sources if needed
                meta = chunk.get("metadata", {})
                # Try various possible keys for the source name
                source = (
                    meta.get("subject") or 
                    meta.get("inc_short_description") or 
                    meta.get("ticket_subject") or 
                    meta.get("short_description") or
                    meta.get("id") or 
                    meta.get("inc_number") or 
                    "Unknown Ticket"
                )
                if source not in seen_sources:
                    citations.append(f"- {source}")
                    seen_sources.add(source)
                    if len(citations) >= 5: # Stop at 5 unique sources
                        break
            
            return json.dumps({
                "answer": answer,
                "citations": citations,
                "chunks": chunks
            })

        except requests.RequestException as e:
            if attempt < 2:
                time.sleep(2)
                continue
            return json.dumps({"answer": f"Query API error: {e}", "citations": [], "chunks": []})
        except Exception as e:
            return json.dumps({"answer": f"Error: {e}", "citations": [], "chunks": []})
