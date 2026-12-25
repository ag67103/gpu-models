# GPU picture-understanding test (Ollama + Qwen2.5-VL 7B)

Test service for a Thikana GPU pool. Serves the OpenAI route `POST /v1/chat/completions` (pictures as `image_url`).

- Build command: `bash build.sh`
- Start command: `bash start.sh`
- Health path: `/`
- Env (optional): `MODEL` (default `qwen2.5vl:7b`)

Try it through the pool address:

    curl $POOL/<service>/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
      -d '{"model":"qwen2.5vl:7b","messages":[{"role":"user","content":[{"type":"text","text":"What is in this picture?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}]}]}'
