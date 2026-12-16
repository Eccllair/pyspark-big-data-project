import getpass

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProjectSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow",
    )

    HOST: str = Field(default="127.0.0.1")
    USER: str = Field(default=getpass.getuser())
    DATABASE: str = Field(default="analytics")
    METASTORE: str = Field(default="thrift://node-1.novalocal:9083")
