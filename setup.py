#!/usr/bin/env python
"""
Setup script for DeepEval project with OpenAI and Ollama support
"""

import subprocess
import os
import sys
from pathlib import Path


def run_command(cmd, description):
    """Run a shell command and report status"""
    print(f"\n📝 {description}...")
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e.stderr}")
        return False


def setup_env():
    """Setup environment file"""
    env_file = ".env"
    env_example = ".env.example"

    if os.path.exists(env_file):
        print(f"⚠️  {env_file} already exists")
        return

    if os.path.exists(env_example):
        print(f"\n📋 Creating {env_file} from {env_example}...")
        with open(env_example, 'r') as f:
            content = f.read()
        with open(env_file, 'w') as f:
            f.write(content)
        print(f"✅ {env_file} created")
        print(f"⚠️  Please update {env_file} with your configuration")
    else:
        print(f"❌ {env_example} not found")


def check_docker():
    """Check if Docker is installed"""
    print("\n🐳 Checking Docker installation...")
    try:
        subprocess.run("docker --version", shell=True, check=True, capture_output=True)
        print("✅ Docker is installed")
        return True
    except subprocess.CalledProcessError:
        print("❌ Docker is not installed")
        print("   Download from: https://www.docker.com/products/docker-desktop")
        return False


def check_docker_compose():
    """Check if Docker Compose is installed"""
    print("\n🐳 Checking Docker Compose installation...")
    try:
        subprocess.run("docker-compose --version", shell=True, check=True, capture_output=True)
        print("✅ Docker Compose is installed")
        return True
    except subprocess.CalledProcessError:
        print("❌ Docker Compose is not installed")
        return False


def build_image():
    """Build Docker image"""
    return run_command("docker-compose build", "Building Docker image")


def start_services():
    """Start Docker services"""
    return run_command("docker-compose up -d", "Starting services")


def pull_ollama_model(model="llama2"):
    """Pull an Ollama model"""
    description = f"Pulling Ollama model: {model}"
    return run_command(f"docker-compose exec -T ollama ollama pull {model}", description)


def check_ollama_ready():
    """Check if Ollama is ready"""
    print("\n⏳ Waiting for Ollama to be ready...")
    for i in range(30):
        try:
            subprocess.run(
                "docker-compose exec -T ollama curl -f http://localhost:11434/api/tags",
                shell=True,
                check=True,
                capture_output=True,
                timeout=5
            )
            print("✅ Ollama is ready")
            return True
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if i % 5 == 0:
                print(f"   Waiting... ({i}s)")
            pass

    print("❌ Ollama did not become ready in time")
    return False


def show_next_steps():
    """Show next steps"""
    print("\n" + "=" * 60)
    print("✅ Setup Complete!")
    print("=" * 60)
    print("\n📋 Next steps:")
    print("\n1. Verify your configuration in .env:")
    print("   - For OpenAI: Add your OPENAI_API_KEY")
    print("   - For Ollama: Models will be downloaded")
    print("\n2. Run the main application:")
    print("   docker-compose exec deepeval python main.py")
    print("\n3. Run tests:")
    print("   docker-compose exec deepeval pytest tests/ -v")
    print("\n4. Check available Ollama models:")
    print("   docker-compose exec ollama ollama list")
    print("\n5. View logs:")
    print("   docker-compose logs -f deepeval")
    print("   docker-compose logs -f ollama")
    print("\n" + "=" * 60)


def main():
    """Main setup function"""
    print("🚀 DeepEval Project Setup")
    print("=" * 60)

    # Check prerequisites
    if not check_docker():
        print("\n❌ Docker is required to proceed")
        sys.exit(1)

    if not check_docker_compose():
        print("\n❌ Docker Compose is required to proceed")
        sys.exit(1)

    # Setup
    setup_env()

    # Build and start
    if not build_image():
        print("\n❌ Failed to build Docker image")
        sys.exit(1)

    if not start_services():
        print("\n❌ Failed to start services")
        sys.exit(1)

    # Wait for Ollama and pull model
    if check_ollama_ready():
        pull_ollama_model("llama2")
    else:
        print("\n⚠️  Could not pull Ollama model, but services are running")
        print("   Try manually: docker-compose exec ollama ollama pull llama2")

    # Show next steps
    show_next_steps()


if __name__ == "__main__":
    main()
