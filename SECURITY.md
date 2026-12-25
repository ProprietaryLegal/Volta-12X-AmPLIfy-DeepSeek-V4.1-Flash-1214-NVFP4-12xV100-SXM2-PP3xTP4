# Security

Please do not describe a security problem in a public issue. Open an issue that says only that you have found one, or write to PLI Labs
through [proprietarylegal.ai](https://proprietarylegal.ai/labs.html), and we will name a private way to send the details.

`scripts/start.sh` starts vLLM's HTTP API server on 127.0.0.1, without a password: keep it on this machine or a
private network, or put something in front of it that asks for one, and run it as an ordinary user. The folder of
saved conversations (`STORE_DIR`) holds what users wrote; it is made readable for its owner only.
