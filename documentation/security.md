# Security

## Implemented
* Passwords are hashed with bcrypt; sessions use signed JWT bearer tokens.
* Every scan endpoint is limited to the signed-in user's own data; other users' scans return 404.
* Uploads are checked for type, size (8 MB by default) and that they decode as an image before processing.
* Scan photos are served with `Cache-Control: private, no-store`, and the client fetches them with caching off. (A one-hour browser
  cache once showed the wrong photo for a scan after scans were deleted and SQLite reused their ids; new databases now use
  AUTOINCREMENT ids, so an id never refers to two different photos.)
* Stored photos are re-encoded as size-capped JPEGs, which removes metadata such as GPS EXIF.
* Request bodies are validated with Pydantic schemas.
* An in-memory rate limiter protects registration/login and scanning.
* Users can delete single scans and their whole account (with all data).
* The model report endpoints expose no file-system paths.
* The application runs fully locally; no cloud inference or external API is needed.

## Known gaps (not fixed)
* A default JWT secret is used when none is configured: set `JWT_SECRET` in `backend/.env` before any real use.
* Uploaded photos are stored as database blobs, not as files on disk.
* SQLite foreign keys are not enforced at the database level (cascade deletes work through the ORM only).
* The rate limiter is per-process memory and is not suitable for several server instances.
* The scan list endpoint loads more data than needed.
* No automated browser end-to-end tests exist.
