# Security

Please do not open a public issue for a security problem. Use GitHub's private vulnerability reporting
("Report a vulnerability" on the Security tab of this repository).

`scripts/start.sh` starts vLLM's HTTP API server on 127.0.0.1, without a password: keep it on this machine or a
private network, or put something in front of it that asks for one, and run it as an ordinary user. The folder of
saved conversations (`STORE_DIR`) holds what users wrote; it is made readable for its owner only.
