use rmcp::{
    ErrorData as McpError, ServerHandler, ServiceExt, handler::server::tool::ToolRouter,
    handler::server::wrapper::Parameters, model::*, tool, tool_handler, tool_router,
    transport::stdio,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

const OPENAI_GENERATIONS_URL: &str = "https://api.openai.com/v1/images/generations";
const OPENAI_EDITS_URL: &str = "https://api.openai.com/v1/images/edits";
const MAX_IMAGE_DOWNLOAD_BYTES: u64 = 50 * 1024 * 1024; // 50 MB

// --- Config ---

#[derive(Deserialize)]
struct Config {
    api_key: String,
    #[serde(default = "default_save_dir")]
    save_dir: String,
}

fn default_save_dir() -> String {
    "/tmp/gpt-image".to_string()
}

static IMAGE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn load_config() -> Result<Config, Box<dyn std::error::Error>> {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".into());
    let path = PathBuf::from(home)
        .join(".config")
        .join("mcp-server-gpt-image")
        .join("config.toml");
    let content = std::fs::read_to_string(&path).map_err(|e| {
        format!(
            "Failed to read config file: {}\n\
             Create it with your OpenAI API key.\n\
             Example:\n\n\
             api_key = \"sk-...\"\n\n\
             Error: {e}",
            path.display()
        )
    })?;
    let config: Config =
        toml::from_str(&content).map_err(|e| format!("Failed to parse {}: {e}", path.display()))?;
    Ok(config)
}

// --- OpenAI API request/response types ---

#[derive(Serialize)]
struct GenerationRequest {
    model: String,
    prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    n: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quality: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    background: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<String>,
}

#[derive(Deserialize)]
struct ImageResponse {
    data: Vec<ImageData>,
}

#[derive(Deserialize)]
struct ImageData {
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    b64_json: Option<String>,
    #[serde(default)]
    revised_prompt: Option<String>,
}

// --- MCP tool parameter types ---

#[derive(Debug, Deserialize, JsonSchema)]
struct GenerateImageParams {
    #[schemars(description = "Text description of the desired image")]
    prompt: String,
    #[schemars(
        description = "Model to use. Options: \"gpt-image-1.5\" (default, latest, best quality), \"gpt-image-1\", \"dall-e-3\", \"dall-e-2\""
    )]
    model: Option<String>,
    #[schemars(
        description = "Number of images to generate (1-10, default 1). DALL-E 3 only supports n=1."
    )]
    n: Option<u8>,
    #[schemars(
        description = "Image size. gpt-image-1: \"1024x1024\" (default), \"1024x1536\", \"1536x1024\". DALL-E 3: \"1024x1024\", \"1792x1024\", \"1024x1792\". DALL-E 2: \"256x256\", \"512x512\", \"1024x1024\"."
    )]
    size: Option<String>,
    #[schemars(
        description = "Image quality. gpt-image-1/1.5: \"low\", \"medium\" (default), \"high\". DALL-E 3: \"standard\", \"hd\"."
    )]
    quality: Option<String>,
    #[schemars(
        description = "Background type (gpt-image-1 only): \"transparent\", \"opaque\", \"auto\" (default)"
    )]
    background: Option<String>,
    #[schemars(
        description = "Output image format (gpt-image-1 only): \"png\" (default), \"jpeg\", \"webp\""
    )]
    output_format: Option<String>,
    #[schemars(
        description = "Response format (DALL-E models only): \"url\" or \"b64_json\". Not supported by gpt-image-1 which always returns b64_json."
    )]
    response_format: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct EditImageParams {
    #[schemars(description = "URL (http/https) or local file path of the source image to edit")]
    image_url: String,
    #[schemars(description = "Natural language edit instructions")]
    prompt: String,
    #[schemars(
        description = "Model to use. Options: \"gpt-image-1.5\" (default, latest), \"gpt-image-1\", \"dall-e-2\". Note: DALL-E 3 does not support editing."
    )]
    model: Option<String>,
    #[schemars(description = "Number of images to generate (1-10, default 1)")]
    n: Option<u8>,
    #[schemars(
        description = "Image size. gpt-image-1: \"1024x1024\" (default), \"1024x1536\", \"1536x1024\". DALL-E 2: \"256x256\", \"512x512\", \"1024x1024\"."
    )]
    size: Option<String>,
    #[schemars(
        description = "Image quality (gpt-image-1 only): \"low\", \"medium\" (default), \"high\""
    )]
    quality: Option<String>,
}

// --- MCP Server ---

#[derive(Clone)]
pub struct GptImageServer {
    api_key: String,
    save_dir: PathBuf,
    http: reqwest::Client,
    tool_router: ToolRouter<Self>,
}

impl GptImageServer {
    async fn call_generation_api(
        &self,
        request: &GenerationRequest,
    ) -> Result<ImageResponse, String> {
        let response = self
            .http
            .post(OPENAI_GENERATIONS_URL)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .json(request)
            .send()
            .await
            .map_err(|e| format!("HTTP request failed: {e}"))?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "failed to read response body".to_string());
            return Err(format!("OpenAI API error ({status}): {body}"));
        }

        response
            .json::<ImageResponse>()
            .await
            .map_err(|e| format!("Failed to parse OpenAI response: {e}"))
    }

    async fn call_edit_api(
        &self,
        image_bytes: Vec<u8>,
        filename: String,
        prompt: String,
        model: String,
        n: Option<u8>,
        size: Option<String>,
        quality: Option<String>,
    ) -> Result<ImageResponse, String> {
        let image_part = reqwest::multipart::Part::bytes(image_bytes)
            .file_name(filename)
            .mime_str("application/octet-stream")
            .map_err(|e| format!("Failed to create multipart image: {e}"))?;

        let mut form = reqwest::multipart::Form::new()
            .part("image", image_part)
            .text("prompt", prompt)
            .text("model", model);

        if let Some(n) = n {
            form = form.text("n", n.to_string());
        }
        if let Some(size) = size {
            form = form.text("size", size);
        }
        if let Some(quality) = quality {
            form = form.text("quality", quality);
        }

        let response = self
            .http
            .post(OPENAI_EDITS_URL)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .multipart(form)
            .send()
            .await
            .map_err(|e| format!("HTTP request failed: {e}"))?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| "failed to read response body".to_string());
            return Err(format!("OpenAI API error ({status}): {body}"));
        }

        response
            .json::<ImageResponse>()
            .await
            .map_err(|e| format!("Failed to parse OpenAI response: {e}"))
    }

    async fn fetch_image_bytes(&self, source: &str) -> Result<(Vec<u8>, String), String> {
        if source.starts_with("http://") || source.starts_with("https://") {
            let resp = self
                .http
                .get(source)
                .send()
                .await
                .map_err(|e| format!("Failed to download image: {e}"))?;

            if !resp.status().is_success() {
                return Err(format!("Failed to download image: HTTP {}", resp.status()));
            }

            if let Some(len) = resp.content_length() {
                if len > MAX_IMAGE_DOWNLOAD_BYTES {
                    return Err(format!(
                        "Image too large: {len} bytes (max {MAX_IMAGE_DOWNLOAD_BYTES})"
                    ));
                }
            }

            let bytes = resp
                .bytes()
                .await
                .map_err(|e| format!("Failed to read image bytes: {e}"))?;

            if bytes.len() as u64 > MAX_IMAGE_DOWNLOAD_BYTES {
                return Err(format!(
                    "Image too large: {} bytes (max {MAX_IMAGE_DOWNLOAD_BYTES})",
                    bytes.len()
                ));
            }

            let filename = source
                .rsplit('/')
                .next()
                .unwrap_or("image.png")
                .split('?')
                .next()
                .unwrap_or("image.png")
                .to_string();

            Ok((bytes.to_vec(), filename))
        } else {
            let bytes = tokio::fs::read(source)
                .await
                .map_err(|e| format!("Failed to read local file '{}': {e}", source))?;

            if bytes.len() as u64 > MAX_IMAGE_DOWNLOAD_BYTES {
                return Err(format!(
                    "Image too large: {} bytes (max {MAX_IMAGE_DOWNLOAD_BYTES})",
                    bytes.len()
                ));
            }

            let filename = std::path::Path::new(source)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("image.png")
                .to_string();

            Ok((bytes, filename))
        }
    }

    async fn format_response(&self, data: &[ImageData], output_format: Option<&str>) -> String {
        let ext = output_format.unwrap_or("png");
        let mut parts = Vec::new();
        for (i, img) in data.iter().enumerate() {
            let label = if data.len() > 1 {
                format!("Image {}:\n", i + 1)
            } else {
                String::new()
            };

            let mut section = label;

            if let Some(url) = &img.url {
                section.push_str(&format!("URL: {url}\n"));
            }
            if let Some(b64) = &img.b64_json {
                match self.save_base64_image(b64, ext).await {
                    Ok(path) => section.push_str(&format!("Saved to: {path}\n")),
                    Err(e) => section.push_str(&format!("Failed to save image: {e}\n")),
                }
            }
            if let Some(revised) = &img.revised_prompt {
                section.push_str(&format!("Revised prompt: {revised}\n"));
            }

            parts.push(section);
        }
        parts.join("\n")
    }

    async fn save_base64_image(&self, b64: &str, ext: &str) -> Result<String, String> {
        use base64::Engine;

        let bytes = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .map_err(|e| format!("Base64 decode error: {e}"))?;

        tokio::fs::create_dir_all(&self.save_dir)
            .await
            .map_err(|e| format!("Failed to create save dir: {e}"))?;

        let counter = IMAGE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let filename = format!("gpt-image-{timestamp}-{counter}.{ext}");
        let path = self.save_dir.join(&filename);

        tokio::fs::write(&path, &bytes)
            .await
            .map_err(|e| format!("Failed to write image: {e}"))?;

        Ok(path.to_string_lossy().to_string())
    }
}

#[tool_router]
impl GptImageServer {
    pub fn new(api_key: String, save_dir: String) -> Self {
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(120))
            .build()
            .expect("Failed to build HTTP client");
        Self {
            api_key,
            save_dir: PathBuf::from(save_dir),
            http,
            tool_router: Self::tool_router(),
        }
    }

    #[tool(
        description = "Generate an image from a text prompt using OpenAI's image generation API"
    )]
    async fn generate_image(
        &self,
        Parameters(params): Parameters<GenerateImageParams>,
    ) -> Result<CallToolResult, McpError> {
        let model = params.model.unwrap_or_else(|| "gpt-image-1.5".to_string());
        let is_gpt_image = model.starts_with("gpt-image");

        let output_fmt = if is_gpt_image {
            params.output_format.clone()
        } else {
            None
        };

        let request = GenerationRequest {
            model,
            prompt: params.prompt,
            n: params.n,
            size: params.size,
            quality: params.quality,
            // background and output_format are gpt-image-1 only
            background: if is_gpt_image {
                params.background
            } else {
                None
            },
            output_format: if is_gpt_image {
                params.output_format
            } else {
                None
            },
            // response_format is DALL-E only (gpt-image-1 always returns b64_json)
            response_format: if is_gpt_image {
                None
            } else {
                params.response_format
            },
        };

        match self.call_generation_api(&request).await {
            Ok(resp) => {
                let text = self
                    .format_response(&resp.data, output_fmt.as_deref())
                    .await;
                Ok(CallToolResult::success(vec![Content::text(text)]))
            }
            Err(e) => Ok(CallToolResult::error(vec![Content::text(e)])),
        }
    }

    #[tool(
        description = "Edit an existing image using natural language instructions via OpenAI's image API. Accepts an image URL or local file path."
    )]
    async fn edit_image(
        &self,
        Parameters(params): Parameters<EditImageParams>,
    ) -> Result<CallToolResult, McpError> {
        let model = params.model.unwrap_or_else(|| "gpt-image-1.5".to_string());

        let (image_bytes, filename) = match self.fetch_image_bytes(&params.image_url).await {
            Ok(result) => result,
            Err(e) => return Ok(CallToolResult::error(vec![Content::text(e)])),
        };

        match self
            .call_edit_api(
                image_bytes,
                filename,
                params.prompt,
                model,
                params.n,
                params.size,
                params.quality,
            )
            .await
        {
            Ok(resp) => {
                let text = self.format_response(&resp.data, None).await;
                Ok(CallToolResult::success(vec![Content::text(text)]))
            }
            Err(e) => Ok(CallToolResult::error(vec![Content::text(e)])),
        }
    }
}

#[tool_handler]
impl ServerHandler for GptImageServer {
    fn get_info(&self) -> ServerInfo {
        ServerInfo::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("mcp-server-gpt-image", env!("CARGO_PKG_VERSION")))
            .with_instructions(
                "OpenAI GPT image generation server. Use generate_image to create images from text prompts, \
                 or edit_image to modify existing images with natural language instructions."
            )
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = load_config()?;
    let server = GptImageServer::new(cfg.api_key, cfg.save_dir);
    let service = server.serve(stdio()).await?;
    service.waiting().await?;
    Ok(())
}
