"""
Application configuration loaded from environment variables.
Copy .env.example to .env and adjust values as needed.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "imbed_images"

    # Embedding models
    siglip_model_id: str = "google/siglip-base-patch16-224"
    openclip_model_name: str = "ViT-B-32"
    openclip_pretrained: str = "laion2b_s34b_b79k"

    # Dimensions (must match model outputs)
    siglip_dim: int = 768
    openclip_dim: int = 512

    # Inference
    device: str = "auto"  # "auto" | "cuda" | "cpu"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"

    # Local image storage (optional — set if serving local files)
    images_dir: str = "data/images"


settings = Settings()
