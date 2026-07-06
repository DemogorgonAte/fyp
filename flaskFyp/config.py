import os
from datetime import timedelta

class Config:
    """Base configuration"""
    SECRET_KEY = 'dev-secret-key'
    SQLALCHEMY_DATABASE_URI = 'sqlite:///fraud_detection.db'
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    REDIS_URL = 'redis://localhost:6379/0'
    
    # Upload settings
    UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
    MAX_CONTENT_LENGTH = 1000 * 1024 * 1024  # 100MB
    
    # Session settings
    PERMANENT_SESSION_LIFETIME = timedelta(hours=24)
    
    # Model settings
    DEFAULT_THRESHOLD = 0.35
    
    # Role-based access
    ROLES = {
        'admin': ['dashboard', 'fraud_reports', 'model_training', 'user_management', 'settings'],
        'banker': ['dashboard', 'fraud_reports', 'settings']
    }

class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True
    ENV = 'development'
