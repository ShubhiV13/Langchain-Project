import os
import sys
import requests
import json
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="Gemini Content Generator API",
    description="Generate content using Google's Gemini AI - Deployed on Render",
    version="1.0.0"
)

# Get API key from environment variables
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found. Please set it in Render environment variables"
    )


# Pydantic models for request/response
class GenerationRequest(BaseModel):
    prompt: str
    style: str = "default"


class GenerationResponse(BaseModel):
    prompt: str
    response: str
    status: str
    model_used: str


class HealthResponse(BaseModel):
    status: str
    message: str
    model: str


def call_gemini_api(prompt: str, model_name: str = "gemini-2.5-flash"):
    """
    Direct API call to Google Gemini without LangChain dependencies
    """
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"

    headers = {
        "Content-Type": "application/json",
    }

    data = {
        "contents": [
            {
                "parts": [
                    {
                        "text": prompt
                    }
                ]
            }
        ]
    }

    try:
        response = requests.post(
            f"{url}?key={GEMINI_API_KEY}",
            headers=headers,
            json=data,
            timeout=30
        )
        response.raise_for_status()

        result = response.json()
        if "candidates" in result and len(result["candidates"]) > 0:
            return result["candidates"][0]["content"]["parts"][0]["text"]
        else:
            raise Exception("No response from Gemini API")

    except requests.exceptions.RequestException as e:
        raise Exception(f"API request failed: {str(e)}")


def initialize_gemini():
    """
    Initialize Gemini with model fallback
    """
    model_names = ["gemini-2.5-flash", "gemini-pro", "gemini-1.0-pro"]

    for model_name in model_names:
        try:
            print(f"🔄 Trying model: {model_name}")
            # Test the model with a simple call
            test_response = call_gemini_api("Say 'OK'", model_name)
            if "OK" in test_response:
                print(f"✅ Successfully connected using: {model_name}")
                return model_name
        except Exception as e:
            print(f"❌ Model {model_name} failed: {e}")
            continue

    raise Exception("All model attempts failed")


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint - API information"""
    return HealthResponse(
        status="success",
        message="Gemini Content Generator API is running!",
        model="gemini-2.5-flash (with fallback)"
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        model_name = initialize_gemini()
        return HealthResponse(
            status="healthy",
            message="API and Gemini connection are working perfectly",
            model=model_name
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")


@app.post("/generate", response_model=GenerationResponse)
async def generate_content(request: GenerationRequest):
    """
    Generate content from prompt - Main endpoint
    """
    try:
        model_name = initialize_gemini()

        # Add style context if specified
        prompt = request.prompt
        if request.style != "default":
            style_contexts = {
                "professional": "You are a professional assistant. Provide a clear, concise, and well-structured response to: ",
                "creative": "You are a creative writer. Provide an engaging, creative response to: ",
                "technical": "You are a technical expert. Provide a detailed, technical response to: ",
                "casual": "You are a friendly assistant. Provide a casual, easy-to-understand response to: "
            }
            prompt = style_contexts.get(request.style, "") + request.prompt

        print(f"🔄 Generating response for prompt: {request.prompt[:50]}...")
        response = call_gemini_api(prompt, model_name)

        return GenerationResponse(
            prompt=request.prompt,
            response=response,
            status="success",
            model_used=model_name
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation error: {str(e)}")


# Keep the original CLI functionality
def generate_content_from_prompt(user_prompt: str):
    """
    Original CLI function
    """
    try:
        model_name = initialize_gemini()
        print(f"\n--- GENERATING RESPONSE (using {model_name}) ---\n")
        result = call_gemini_api(user_prompt, model_name)
        print(result)
        return result
    except Exception as e:
        print(f"\n[API CALL ERROR] An error occurred during generation: {e}")
        return None


def cli_main():
    """Original CLI main function"""
    print("Welcome to the Gemini Content Generator.")
    try:
        user_prompt = input("Enter your full prompt (e.g., 'Explain the difference between Java and Javascript'):\n> ")

        if not user_prompt.strip():
            print("No prompt entered. Exiting.")
        else:
            generate_content_from_prompt(user_prompt=user_prompt)

    except ValueError as e:
        print(f"\n[ERROR] {e}")
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
    except Exception as e:
        print(f"\n[CRITICAL SCRIPT ERROR] An unexpected error occurred: {e}")


if __name__ == "__main__":
    # Check if running as API (with --api flag) or CLI
    if "--api" in sys.argv:
        # Run as FastAPI server
        port = int(os.getenv("PORT", 8000))
        print(f"🚀 Starting FastAPI server on port {port}...")
        uvicorn.run("generator:app", host="0.0.0.0", port=port, reload=False)
    else:
        # Run as CLI tool
        cli_main()