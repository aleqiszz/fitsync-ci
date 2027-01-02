"""FitSync Wardrobe and Insights AI service. Run: uvicorn main:app --reload --port 8000."""
import io
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

import features
import insights
import stylist
import tagger
from env_config import load_service_env

load_service_env()

app = FastAPI(
    title='FitSync Wardrobe and Insights AI',
    version='1.0.0',
    description='AI endpoints for Wardrobe tagging/embeddings and Wardrobe Insights.',
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv('ALLOW_ORIGINS', '*').split(','),
    allow_methods=['*'],
    allow_headers=['*'],
)


def flatten_on_white(img: Image.Image) -> Image.Image:
    """Put transparent cut-out photos on white before the AI looks at them."""
    img = img.convert('RGBA')
    bg = Image.new('RGBA', img.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, img).convert('RGB')


@app.get('/health')
def health():
    return {'ok': True}


@app.post('/embed')
async def embed(file: UploadFile = File(...)):
    try:
        img = flatten_on_white(Image.open(io.BytesIO(await file.read())))
    except Exception:
        raise HTTPException(400, 'Could not read that image.')
    return {
        'embedding': features.embed_images([img])[0].tolist(),
        'color_feat': features.color_feat(img).tolist(),
    }


@app.post('/tag')
async def tag(photo: UploadFile = File(...)):
    """Suggest tags and an item fingerprint without saving anything."""
    try:
        img = Image.open(io.BytesIO(await photo.read())).convert('RGBA')
    except Exception:
        raise HTTPException(400, 'Could not read that image.')
    img = flatten_on_white(img)
    garments = stylist.detect_garments(img)
    result = tagger.suggest(img, garments)
    result['embedding'] = features.embed_images([img])[0].tolist()
    return result


class InsightItem(BaseModel):
    id: str
    name: str | None = None
    category: str
    subtype: str | None = None
    color: str = '#808080'
    pattern: str | None = 'plain'
    season: str | None = 'all'
    formality: int | None = None
    formality_levels: list[int] | None = None
    wear_count: int | None = 0
    last_worn_at: str | None = None
    created_at: str | None = None
    price: float | None = None
    embedding: list[float] | None = None


class WearRow(BaseModel):
    item_id: str
    worn_on: str


class InsightsRequest(BaseModel):
    items: list[InsightItem]
    wears: list[WearRow] = []
    today: str | None = None


class ShoppingRequest(BaseModel):
    candidate: InsightItem
    items: list[InsightItem]
    wears: list[WearRow] = []
    today: str | None = None

class OptimizeRequest(BaseModel):
    candidates: list[InsightItem]
    items: list[InsightItem]
    wears: list[WearRow] = []
    budget: float = 150.0
    max_picks: int = 3
    today: str | None = None


def ask_llm(prompt: str, max_tokens: int = 400):
    """Use a configured chat provider for the optional natural-language insight."""
    try:
        if os.getenv('GEMINI_API_KEY'):
            from google import genai

            client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])
            res = client.models.generate_content(
                model=os.getenv('GEMINI_MODEL', 'gemini-2.5-flash'),
                contents=prompt,
            )
            return res.text
        if os.getenv('ANTHROPIC_API_KEY'):
            import anthropic

            msg = anthropic.Anthropic(api_key=os.environ['ANTHROPIC_API_KEY']).messages.create(
                model=os.getenv('ANTHROPIC_MODEL', 'claude-sonnet-5-5'),
                max_tokens=max_tokens,
                messages=[{'role': 'user', 'content': prompt}],
            )
            return msg.content[0].text
    except Exception:
        return None
    return None


def llm_wardrobe_note(report):
    """Return an optional short summary based only on the computed insight facts."""
    gaps = [g['title'] for g in report['gaps'][:3]]
    summary = report['summary']
    prompt = (
        'You are a friendly stylist. In two short sentences, tell the user what stands out about their wardrobe. '
        f"Facts: {summary['items']} items, {summary['worn_recently']} worn in the last "
        f"{summary['window_days']} days, {summary['never_worn']} never worn, "
        f"{summary['rarely_worn']} rarely worn. Main gaps: {gaps}. "
        'Do not invent facts. No lists.'
    )
    text = ask_llm(prompt, 150)
    return text.strip() if text else None


@app.post('/insights')
def wardrobe_insights(req: InsightsRequest):
    """Return wardrobe usage, hard-to-wear pieces, and wardrobe gaps."""
    items = [item.model_dump() for item in req.items][:500]
    report = insights.analyze(items, [wear.model_dump() for wear in req.wears][:5000], req.today)
    report['note'] = llm_wardrobe_note(report) if len(items) >= 4 else None
    return report


@app.post('/shopping-check')
def shopping_check(req: ShoppingRequest):
    """Check a potential purchase against the user's wardrobe."""
    return insights.shopping_check(
        req.candidate.model_dump(),
        [item.model_dump() for item in req.items][:500],
        [wear.model_dump() for wear in req.wears][:5000],
        req.today,
    )

@app.post('/shopping-optimize')
def shopping_optimize(req: OptimizeRequest):
    """Pick the best bundle from the user's thinking-of-buying list within a budget."""
    return insights.optimize_shopping(
        [c.model_dump() for c in req.candidates][:50],
        [item.model_dump() for item in req.items][:500],
        [wear.model_dump() for wear in req.wears][:5000],
        today=req.today,
        budget=req.budget,
        max_picks=req.max_picks,
    )
