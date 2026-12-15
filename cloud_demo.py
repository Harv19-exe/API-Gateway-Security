"""Authenticated HTTPS lab adapter for Render; original local launcher unchanged."""
import base64
import hmac
import os
import re
from pathlib import Path
from alpha.app import create_app
from alpha.model import load_serving
from starlette.responses import JSONResponse

class DemoBoundary:
    def __init__(self, app, hostname, password):
        if not re.fullmatch(r'[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?\.onrender\.com', hostname):
            raise ValueError('Set a valid RENDER_EXTERNAL_HOSTNAME')
        if len(password) < 24 or not password.isascii():
            raise ValueError('DEMO_PASSWORD must be an ASCII secret of at least 24 characters')
        self.app = app
        self.host = hostname.encode('ascii')
        self.origin = b'https://' + self.host
        self.authorization = b'Basic ' + base64.b64encode(b'lecturer:' + password.encode('ascii'))

    async def __call__(self, scope, receive, send):
        if scope['type'] == 'lifespan':
            return await self.app(scope, receive, send)
        if scope['type'] != 'http':
            return await send({'type':'websocket.close','code':1008})
        headers = scope.get('headers', [])
        def values(name): return [v for k,v in headers if k.lower()==name]
        async def reply(code, detail, extra=None):
            response = JSONResponse({'detail':detail}, status_code=code,
                headers={'Cache-Control':'no-store','X-Content-Type-Options':'nosniff', **(extra or {})})
            await response(scope, receive, send)
        # Health check reveals no app data. Render's infrastructure terminates HTTPS.
        if scope['path'] == '/healthz' and scope['method'] == 'GET':
            return await reply(200, 'ready')
        if values(b'host') != [self.host]:
            return await reply(400, 'invalid_host')
        # Do not trust client-supplied forwarded headers. Render must enforce TLS at its edge.
        origins = values(b'origin')
        if origins and origins != [self.origin]:
            return await reply(403, 'invalid_origin')
        if scope['method'] not in ('GET','HEAD','OPTIONS') and origins != [self.origin]:
            return await reply(403, 'same_origin_required')
        auth = values(b'authorization')
        if len(auth)!=1 or not hmac.compare_digest(auth[0], self.authorization):
            return await reply(401, 'authentication_required', {'WWW-Authenticate':'Basic realm="API Gateway Lab", charset="UTF-8"'})
        # Authenticate and verify the external origin BEFORE adapting to the unmodified loopback app.
        # Never forward credentials, cookies or proxy headers into model input or audit.
        remove={b'host',b'origin',b'authorization',b'cookie',b'forwarded',b'x-forwarded-for',b'x-forwarded-host',b'x-forwarded-proto',b'x-forwarded-port'}
        adapted=[(k,v) for k,v in headers if k.lower() not in remove]
        adapted.append((b'host',b'127.0.0.1'))
        if origins: adapted.append((b'origin',b'http://127.0.0.1'))
        inner=dict(scope, headers=adapted, scheme='http', server=('127.0.0.1',80))
        return await self.app(inner, receive, send)

def build_app():
    hostname=os.environ.get('RENDER_EXTERNAL_HOSTNAME','')
    password=os.environ.get('DEMO_PASSWORD','')
    # Validate settings before loading model and opening database.
    boundary=DemoBoundary(None,hostname,password)
    model, receipt=load_serving('business')
    app=create_app(model,Path('runtime/cloud-demo.sqlite3'),'monitor')
    app.state.model_receipt=receipt
    boundary.app=app
    return boundary
