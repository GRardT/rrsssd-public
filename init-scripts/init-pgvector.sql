-- Enable pgvector extension for vector operations
CREATE EXTENSION IF NOT EXISTS vector;

-- Create schema for deduper
CREATE SCHEMA IF NOT EXISTS deduper;
