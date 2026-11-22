import os


def main() -> None:
    import uvicorn

    uvicorn.run("local_gpt.server:app", host="127.0.0.1", port=int(os.getenv("LOCAL_GPT_PORT", "8787")))
