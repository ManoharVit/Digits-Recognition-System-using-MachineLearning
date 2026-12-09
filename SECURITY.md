# Security and deployment boundary

DigitLab is an offline-capable, loopback-only single-user research application.
Do not deploy on a public interface or through a public reverse proxy.
There is no identity provider, password, session, JWT or remote authorization.
Local processes are trusted; Host, peer, Origin and required custom request
header are browser-cross-origin defenses, not authentication.

The launcher disables proxy headers and access logging, uses one worker,
binds 127.0.0.1 and serializes inference. PNG/JPEG body and pixel limits,
one active request, upload timeout, memory-backed multipart, model integrity,
CSP and no-store responses are defense in depth. Only trusted pinned models
may be loaded. Never deserialize untrusted joblib/pickle/Keras artifacts.
No persistent upload storage or user-image logging is implemented.

Report suspected vulnerabilities privately to the repository owner through
an established private channel; do not post exploitable details or credentials
in public issues. No security contact email has been approved. No formal
security support SLA or public security certification is claimed.
Known dependency findings and limitations belong in the release report.
