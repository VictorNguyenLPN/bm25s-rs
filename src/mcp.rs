//! Read-only MCP tools backed by the same index and tokenizer as the CLI.

use std::io;
use std::sync::Arc;

use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{CallToolResult, ErrorData, Implementation, ServerCapabilities, ServerConfig};
use rmcp::{ServerHandler, ServiceExt, schemars, tool, tool_handler, tool_router, transport};
use serde::Deserialize;
use serde_json::json;

use crate::Index;

#[derive(Debug, Deserialize, schemars::JsonSchema)]
struct Retrieve {
    /// Search text, processed with the index's tokenizer.
    query: String,
    /// Number of results. Defaults to ten or the size of the corpus, whichever is smaller.
    k: Option<usize>,
}

#[derive(Clone)]
struct SearchServer {
    index: Arc<Index>,
}

#[tool_router]
impl SearchServer {
    #[tool(description = "Retrieve the highest-scoring documents from the BM25 index")]
    fn retrieve(
        &self,
        Parameters(args): Parameters<Retrieve>,
    ) -> Result<CallToolResult, ErrorData> {
        let k = args.k.unwrap_or_else(|| self.index.num_docs().min(10));
        let hits = self
            .index
            .search(&args.query, k)
            .map_err(|error| ErrorData::invalid_params(error.to_string(), None))?;
        Ok(CallToolResult::structured(json!({"hits": hits})))
    }

    #[tool(description = "Get the loaded index's size, backend, and scoring configuration")]
    fn get_info(&self) -> CallToolResult {
        CallToolResult::structured(json!({
            "num_docs": self.index.num_docs(),
            "vocab_size": self.index.vocabulary().len(),
            "backend": "rust",
            "scoring": self.index.scoring(),
        }))
    }
}

#[tool_handler]
impl ServerHandler for SearchServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_server_info(
            Implementation::new(env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION")),
        )
    }
}

/// Run the `retrieve` and `get_info` tools over MCP stdio until the client disconnects.
/// The caller must reserve stdout for MCP messages.
pub async fn serve_stdio(index: Index) -> io::Result<()> {
    SearchServer {
        index: Arc::new(index),
    }
    .serve(transport::stdio())
    .await
    .map_err(io::Error::other)?
    .waiting()
    .await
    .map_err(io::Error::other)?;
    Ok(())
}
