import express from 'express';
import cors from 'cors';
import multer from 'multer';
import { fileURLToPath } from 'url';
import { dirname, join } from 'path';
import { ChromaClient } from 'chromadb';
import 'dotenv/config';


const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

const app = express();
const upload = multer({ storage: multer.memoryStorage() });
app.use(cors());
app.use(express.json());
app.use(express.static(join(__dirname, 'public')));

let chromaCollection = null;
const COLLECTION_NAME = 'rag_documents';


const client = new ChromaClient({
    path: "http://127.0.0.1:8000" 
});

async function getEmbedding(text) {
    const res = await fetch('https://api.openai.com/v1/embeddings', {
        method: 'POST',
        headers: {
            'content-type': 'application/json',
            Authorization: `Bearer ${process.env.OPENAI_API_KEY}`
        },
        body: JSON.stringify({
            model: 'text-embedding-3-small',
            input: text
        })
    });
    const data = await res.json();
    return data.data[0].embedding;
}

async function splitText(text, chunkSize = 300, chunkOverlap = 50) {
    const chunks = [];
    let startIndex = 0;
    
    while (startIndex < text.length) {
        let endIndex = startIndex + chunkSize;
        if (endIndex >= text.length) {
            chunks.push(text.slice(startIndex));
            break;
        }
        const lastSpace = text.lastIndexOf(' ', endIndex);
        if (lastSpace > startIndex + chunkSize / 2) {
            endIndex = lastSpace;
        }
        chunks.push(text.slice(startIndex, endIndex));
        startIndex = endIndex - chunkOverlap;
    }
    
    return chunks;
}

async function extractTextFromFile(file, mimetype) {
    if (mimetype === 'application/pdf') {
        const pdfjsLib = await import('pdfjs-dist');
        pdfjsLib.GlobalWorkerOptions.workerSrc = 'pdfjs-dist/build/pdf.worker.mjs';
        
        const loadingTask = pdfjsLib.getDocument({ data: file.buffer });
        const pdfDoc = await loadingTask.promise;
        let fullText = '';
        
        for (let i = 1; i <= pdfDoc.numPages; i++) {
            const page = await pdfDoc.getPage(i);
            const textContent = await page.getTextContent();
            const pageText = textContent.items.map(item => item.str).join(' ');
            fullText += pageText + '\n\n';
        }
        
        return fullText.trim();
    }
    return file.buffer.toString('utf-8');
}

async function processAndStoreDocument(file) {
    const text = await extractTextFromFile(file, file.mimetype);
    const chunks = await splitText(text);
    
    const vectors = [];
    for (let i = 0; i < chunks.length; i++) {
        const embedding = await getEmbedding(chunks[i]);
        vectors.push({
            id: `chunk-${i}`,
            embedding: embedding,
            metadata: { text: chunks[i] }
        });
    }
    
    try {
        chromaCollection = await client.getOrCreateCollection({
            name: COLLECTION_NAME,
            embeddingFunction: null
        });
    } catch (e) {
        chromaCollection = await client.getCollection({
            name: COLLECTION_NAME,
            embeddingFunction: null
        });
    }
    
    chromaCollection.add({
        ids: vectors.map(v => v.id),
        embeddings: vectors.map(v => v.embedding),
        metadatas: vectors.map(v => v.metadata)
    });
    
    return chunks.length;
}

async function searchRelevantChunks(query, topK = 3) {
    const queryEmbedding = await getEmbedding(query);
    
    const results = await chromaCollection.query({
        queryEmbeddings: [queryEmbedding],
        nResults: topK,
        include: ['metadatas', 'distances']
    });
    
    return results.metadatas[0].map(m => m.text);
}

async function getAnswerFromOpenAI(question, relevantChunks) {
    const contextText = relevantChunks.join('\n\n');
    
    const prompt = `Use the following context to answer the question: ${contextText}, Question: ${question}`;
    
    const res = await fetch('https://api.openai.com/v1/chat/completions', {
        method: 'POST',
        headers: {
            'content-type': 'application/json',
            Authorization: `Bearer ${process.env.OPENAI_API_KEY}`
        },
        body: JSON.stringify({
            model: 'gpt-4o-mini',
            messages: [
                { role: 'user', content: prompt },
                { role: 'developer', content: 'You are a helpful assistant that answers based only on provided context' }
            ]
        })
    });
    
    const data = await res.json();
    return data.choices[0].message.content;
}

app.post('/upload', upload.single('file'), async (req, res) => {
    try {
        if (!req.file) {
            return res.status(400).json({ error: 'No file uploaded' });
        }
        
        const validTypes = ['text/plain', 'application/pdf'];
        if (!validTypes.includes(req.file.mimetype)) {
            return res.status(400).json({ error: 'Only .txt and .pdf files are supported' });
        }
        
        const chunkCount = await processAndStoreDocument(req.file);
        
        res.json({
            success: true,
            message: `File processed successfully. Created ${chunkCount} chunks.`,
            filename: req.file.originalname
        });
    } catch (error) {
        console.error('Upload error:', error);
        res.status(500).json({ error: error.message });
    }
});

app.post('/clear', async (req, res) => {
    try {
        await client.deleteCollection({ name: COLLECTION_NAME });
        chromaCollection = null;
        res.json({ success: true, message: 'Database cleared successfully' });
    } catch (error) {
        console.error('Clear error:', error);
        res.status(500).json({ error: error.message });
    }
});

app.post('/ask', async (req, res) => {
    try {
        const { question } = req.body;
        
        if (!question) {
            return res.status(400).json({ error: 'Question is required' });
        }
        
        if (!chromaCollection) {
            return res.status(400).json({ error: 'No document uploaded yet. Please upload a document first.' });
        }
        
        const relevantChunks = await searchRelevantChunks(question);
        
        if (!relevantChunks || relevantChunks.length === 0) {
            return res.json({
                answer: 'No relevant information found in the uploaded document.',
                sources: []
            });
        }
        
        const answer = await getAnswerFromOpenAI(question, relevantChunks);
        
        res.json({
            answer,
            sources: relevantChunks.map((content, i) => ({
                content: content.substring(0, 200) + '...',
                score: i + 1
            }))
        });
    } catch (error) {
        console.error('Ask error:', error);
        res.status(500).json({ error: error.message });
    }
});

app.get('/status', async (req, res) => {
    res.json({ 
        ready: chromaCollection !== null,
        collection: COLLECTION_NAME
    });
});

const PORT = process.env.PORT || 3000;

app.listen(PORT, () => {
    console.log(`RAG Chatbot running at http://localhost:${PORT}`);
    console.log('Note: Make sure ChromaDB is running (docker run -p 8000:8000 chromadb/chroma)');
});
