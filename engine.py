import os
import random
import uuid

import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

from tqdm import tqdm

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = SentenceTransformer(
    'jinaai/jina-clip-v2',
    trust_remote_code=True,
    truncate_dim=1024,
    device=device
)

if not os.path.exists('image_store'):
    client = QdrantClient(path="image_store")

    all_images = [os.path.join('archive/Images',f) for f in os.listdir('archive/Images')]
    images = random.sample(all_images, 300)
    embeddings = [model.encode(img, normalize_embeddings=True, device=device) for img in tqdm(images, desc='Embedding')]

    client.create_collection(
        collection_name='images',
        vectors_config=VectorParams(size=len(embeddings[0]), distance=Distance.COSINE)
    )

    client.upsert(
        collection_name='images',
        points=[
            PointStruct(id=str(uuid.uuid4()), vector=embeddings[i], payload={'path': images[i]})
            for i in range(len(images))
        ]
    )
else: 
    client = QdrantClient(path="image_store")

print('Done!')

search_query = input('Enter query:')
query_embedding = model.encode(search_query, normalize_embeddings=True, device=device)

results = client.query_points(collection_name='images', query=query_embedding, limit=5).points

for r in results:
    print(r.payload['path'])