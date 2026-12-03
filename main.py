import os
import base64
from fastapi.responses import FileResponse, Response
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI

app = FastAPI(title="RENDER AI STUDIO API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://christiekourd-coder.github.io"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

MAX_FILE_SIZE = 20 * 1024 * 1024
ALLOWED_TYPES = {
    "image/png", "image/jpeg", "image/webp"
}

def read_image(upload: UploadFile):
    if upload.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Use PNG, JPG or WEBP images."
        )
    return upload.filename, upload.file.read(), upload.content_type

@app.get("/")
def home():
    return FileResponse("index.html")
    


@app.get("/robots.txt")
def robots():
    return Response(
        content="""User-agent: *
Allow: /

Sitemap: https://render-ai-studio.onrender.com/sitemap.xml
""",
        media_type="text/plain"
    )


@app.get("/sitemap.xml")
def sitemap():
    return Response(
        content="""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://render-ai-studio.onrender.com/</loc>
  </url>
</urlset>""",
        media_type="application/xml"
    )

def health():
    return {"status": "ok"}

@app.post("/api/render")
async def render_image(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    reference: UploadFile | None = File(None),
    mask: UploadFile | None = File(None),
):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="AI service is not configured."
        )

    if not prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter an editing prompt."
        )

    try:
        source_bytes = await image.read()
        if len(source_bytes) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="Source image is too large (20 MB max)."
            )
        if image.content_type not in ALLOWED_TYPES:
            raise HTTPException(
                status_code=400,
                detail="Source must be PNG, JPG or WEBP."
            )

        images = [
            (image.filename or "source.png",
             source_bytes,
             image.content_type)
        ]

        if reference and reference.filename:
            ref_bytes = await reference.read()
            if len(ref_bytes) > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail="Reference image is too large."
                )
            if reference.content_type not in ALLOWED_TYPES:
                raise HTTPException(
                    status_code=400,
                    detail="Reference must be PNG, JPG or WEBP."
                )
            images.append((
                reference.filename,
                ref_bytes,
                reference.content_type
            ))

        edit_prompt = (
            "You are an expert architectural visualization editor. "
            "Create a photorealistic edit of the supplied interior image. "
            "Respect the original architecture, geometry, camera angle, "
            "composition and furniture layout. Do not redesign the room. "
            "Apply the requested material and lighting changes carefully. "
            "User instructions: " + prompt.strip()
        )

        params = {
            "model": "gpt-image-2.5-sunburst",
            "image": images,
            "prompt": edit_prompt,
            "quality": "high",
        }

        if mask and mask.filename:
            mask_bytes = await mask.read()
            if len(mask_bytes) > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail="Mask image is too large."
                )
            if mask.content_type != "image/png":
                raise HTTPException(
                    status_code=400,
                    detail="Mask must be a PNG image."
                )
            params["mask"] = (
                mask.filename,
                mask_bytes,
                "image/png"
            )

        client = OpenAI(api_key=api_key)
        result = client.images.edit(**params)

        if not result.data or not result.data[0].b64_json:
            raise HTTPException(
                status_code=502,
                detail="The AI did not return an image."
            )

        return {
            "status": "success",
            "image": result.data[0].b64_json,
            "format": "png"
        }

    except HTTPException:
        raise
    
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Image processing failed: {str(exc)}"
        )

    
