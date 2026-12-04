# main.py
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.requests import Request
from starlette.templating import Jinja2Templates


# Initialize FastAPI application
app = FastAPI()

# Mount the static directory to serve CSS, JS, images and other assets
app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static",
)

# Initialize Jinja2 templates engine pointing at the templates directory
templates = Jinja2Templates(directory="templates")

# External links used in the application
TELEGRAM_URL = "https://t.me/vlg_support_bot"


@app.get("/")
async def index(request: Request):
    """Render the landing page of the digital support consultant."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/chat")
async def go_to_chat() -> RedirectResponse:
    """Redirect users to the Telegram chat bot."""
    return RedirectResponse(url=TELEGRAM_URL)


@app.get("/pdf")
async def download_pdf() -> RedirectResponse:
    """Redirect users to download the support PDF.

    If the PDF does not exist, the redirect will still occur without raising an error.
    """
    return RedirectResponse(url="/static/information.pdf")
