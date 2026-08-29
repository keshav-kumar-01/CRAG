#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "llama.h"
#include "sqlite3.h" 

#define EMBED_MODEL_PATH "data/model/nomic-embed-text-v1.5.f16.gguf"
#define GEN_MODEL_PATH "data/model/tinyllama-1.1b-chat-v1.0-q4_k_m.gguf"
#define DOC_PATH "data/docs/test.txt"
#define DB_PATH "data/db/rag.db"

#define CHUNK_SIZE 1000
#define MAX_CHUNKS 100

typedef struct {
    char text[CHUNK_SIZE + 1];
} DocumentChunk;

// ============================================================================
// 1. FILE I/O & CHUNKING
// ============================================================================
char* read_file(const char* filepath) {
    FILE *file = fopen(filepath, "r");
    if (!file) return NULL;
    fseek(file, 0, SEEK_END);
    long length = ftell(file);
    fseek(file, 0, SEEK_SET);
    char *buffer = malloc(length + 1);
    if (buffer) {
        fread(buffer, 1, length, file);
        buffer[length] = '\0';
    }
    fclose(file);
    return buffer;
}

int chunk_document(const char* text, DocumentChunk* chunks) {
    int count = 0, len = (int)strlen(text), pos = 0;
    while (pos < len && count < MAX_CHUNKS) {
        int copy_len = CHUNK_SIZE;
        if (pos + copy_len > len) {
            copy_len = len - pos;
        } else {
            while (copy_len > 0 && text[pos + copy_len] != ' ' && text[pos + copy_len] != '\n') copy_len--;
            if (copy_len == 0) copy_len = CHUNK_SIZE; 
        }
        strncpy(chunks[count].text, text + pos, copy_len);
        chunks[count].text[copy_len] = '\0';
        count++; pos += copy_len;
    }
    return count;
}

// ============================================================================
// 2. MATH & EMBEDDING
// ============================================================================
float cosine_similarity(const float *vec1, const float *vec2, int dim) {
    float dot = 0.0f, norm1 = 0.0f, norm2 = 0.0f;
    for (int i = 0; i < dim; i++) {
        dot += vec1[i] * vec2[i];
        norm1 += vec1[i] * vec1[i];
        norm2 += vec2[i] * vec2[i];
    }
    if (norm1 == 0.0f || norm2 == 0.0f) return 0.0f;
    return dot / (sqrtf(norm1) * sqrtf(norm2));
}

float* generate_embedding(struct llama_context *ctx, struct llama_model *model, const char *text) {
    int n_max_tokens = 2048;
    llama_token *tokens = malloc(n_max_tokens * sizeof(llama_token));
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int n_tokens = llama_tokenize(vocab, text, (int)strlen(text), tokens, n_max_tokens, true, false);
    if (n_tokens < 0) n_tokens = n_max_tokens; 

    struct llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    batch.n_tokens = n_tokens;
    for (int i = 0; i < n_tokens; i++) {
        batch.token[i] = tokens[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i == n_tokens - 1);
    }

    float *final_embedding = NULL;
    if (llama_encode(ctx, batch) == 0) {
        float *internal_embd = llama_get_embeddings_seq(ctx, batch.seq_id[0][0]);
        if (!internal_embd) internal_embd = llama_get_embeddings_ith(ctx, n_tokens - 1);
        if (internal_embd) {
            int n_embd = llama_n_embd(model);
            final_embedding = malloc(n_embd * sizeof(float));
            memcpy(final_embedding, internal_embd, n_embd * sizeof(float));
        }
    }
    llama_batch_free(batch);
    free(tokens);
    return final_embedding;
}

// ============================================================================
// 3. GENERATION LOGIC
// ============================================================================
void generate_answer(const char* retrieved_context, const char* user_query) {
    struct llama_model_params model_params = llama_model_default_params();
    struct llama_model * model = llama_load_model_from_file(GEN_MODEL_PATH, model_params);
    if (!model) return;

    struct llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 2048; 
    struct llama_context * ctx = llama_new_context_with_model(model, ctx_params);
    const struct llama_vocab * vocab = llama_model_get_vocab(model);

    char prompt[4096];
    snprintf(prompt, sizeof(prompt), 
        "<|system|>\nYou are a highly intelligent AI. Answer based strictly on the provided context.</s>\n"
        "<|user|>\nContext: %s\nQuestion: %s</s>\n"
        "<|assistant|>\n", 
        retrieved_context, user_query);

    int n_max_tokens = 2048;
    llama_token *tokens = malloc(n_max_tokens * sizeof(llama_token));
    int n_prompt_tokens = llama_tokenize(vocab, prompt, (int)strlen(prompt), tokens, n_max_tokens, true, true);

    struct llama_batch batch = llama_batch_init(n_max_tokens, 0, 1);
    batch.n_tokens = n_prompt_tokens;
    for (int i = 0; i < n_prompt_tokens; i++) {
        batch.token[i] = tokens[i]; batch.pos[i] = i; batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0; batch.logits[i] = (i == n_prompt_tokens - 1); 
    }

    printf("\n[ASSISTANT]: ");
    fflush(stdout);

    if (llama_decode(ctx, batch) == 0) {
        int n_vocab = llama_vocab_n_tokens(vocab);
        int current_pos = n_prompt_tokens;
        while (current_pos < 2048) {
            float *logits = llama_get_logits_ith(ctx, batch.n_tokens - 1);
            llama_token new_token_id = 0; float max_logit = -1e9;
            for (int i = 0; i < n_vocab; i++) {
                if (logits[i] > max_logit) { max_logit = logits[i]; new_token_id = i; }
            }
            if (llama_vocab_is_eog(vocab, new_token_id)) break; 
            char token_str[128];
            int len = llama_token_to_piece(vocab, new_token_id, token_str, sizeof(token_str), 0, true);
            if (len > 0) { printf("%.*s", len, token_str); fflush(stdout); }

            batch.n_tokens = 1; batch.token[0] = new_token_id; batch.pos[0] = current_pos;
            batch.n_seq_id[0] = 1; batch.seq_id[0][0] = 0; batch.logits[0] = true;
            if (llama_decode(ctx, batch) != 0) break;
            current_pos++;
        }
    }
    printf("\n");
    llama_batch_free(batch); free(tokens); llama_free(ctx); llama_free_model(model);
}

// ============================================================================
// 4. PERSISTENT INTERACTIVE RAG PIPELINE
// ============================================================================
int main() {
    llama_backend_init();
    llama_log_set(NULL, NULL); 

    sqlite3 *db;
    if (sqlite3_open(DB_PATH, &db) != SQLITE_OK) {
        printf("Error opening SQLite Database: %s\n", sqlite3_errmsg(db));
        return 1;
    }

    const char *sql_create = "CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, text TEXT, embedding BLOB);";
    sqlite3_exec(db, sql_create, 0, 0, 0);

    int db_count = 0;
    sqlite3_stmt *stmt;
    sqlite3_prepare_v2(db, "SELECT COUNT(*) FROM chunks;", -1, &stmt, NULL);
    if (sqlite3_step(stmt) == SQLITE_ROW) db_count = sqlite3_column_int(stmt, 0);
    sqlite3_finalize(stmt);

    // --- DB INGESTION PHASE (Runs only if DB is empty) ---
    if (db_count == 0) {
        printf("[SYSTEM] Database empty. Ingesting %s...\n", DOC_PATH);
        char *full_document = read_file(DOC_PATH);
        if (full_document) {
            struct llama_model_params model_params = llama_model_default_params();
            struct llama_model *embed_model = llama_load_model_from_file(EMBED_MODEL_PATH, model_params);
            struct llama_context_params ctx_params = llama_context_default_params();
            ctx_params.embeddings = true; ctx_params.n_ctx = 2048; ctx_params.n_batch = 2048; ctx_params.n_ubatch = 2048;   
            struct llama_context *embed_ctx = llama_new_context_with_model(embed_model, ctx_params);
            int dim = llama_n_embd(embed_model);

            DocumentChunk chunks[MAX_CHUNKS];
            int num_chunks = chunk_document(full_document, chunks);
            free(full_document);

            for (int i = 0; i < num_chunks; i++) {
                float *embd = generate_embedding(embed_ctx, embed_model, chunks[i].text);
                if (embd) {
                    sqlite3_prepare_v2(db, "INSERT INTO chunks (text, embedding) VALUES (?, ?);", -1, &stmt, NULL);
                    sqlite3_bind_text(stmt, 1, chunks[i].text, -1, SQLITE_TRANSIENT);
                    sqlite3_bind_blob(stmt, 2, embd, dim * sizeof(float), SQLITE_TRANSIENT);
                    sqlite3_step(stmt);
                    sqlite3_finalize(stmt);
                    free(embd);
                }
            }
            printf("[SYSTEM] Ingestion complete. Saved %d chunks to database.\n", num_chunks);
            llama_free(embed_ctx);
            llama_free_model(embed_model);
        }
    } else {
        printf("[SYSTEM] Database active. Found %d cached document chunks.\n", db_count);
    }

    // Mute all standard error output to keep the chat interface pristine
    #ifdef _WIN32
        freopen("nul", "w", stderr);
    #else
        freopen("/dev/null", "w", stderr);
    #endif

    // --- INTERACTIVE CHAT LOOP ---
    printf("\n[SYSTEM] RAG Chat Initialized. Type 'exit' or 'quit' to close.\n");
    
    while (1) {
        char query[512];
        printf("\n> ");
        if (!fgets(query, sizeof(query), stdin)) break;
        query[strcspn(query, "\n")] = '\0';

        // Exit conditions
        if (strcmp(query, "exit") == 0 || strcmp(query, "quit") == 0) {
            printf("[SYSTEM] Exiting system. Goodbye!\n");
            break;
        }
        if (strlen(query) == 0) continue;

        // 1. Load Embedding Model specifically for this query
        struct llama_model_params model_params = llama_model_default_params();
        struct llama_model *embed_model = llama_load_model_from_file(EMBED_MODEL_PATH, model_params);
        struct llama_context_params ctx_params = llama_context_default_params();
        ctx_params.embeddings = true; ctx_params.n_ctx = 2048; ctx_params.n_batch = 2048; ctx_params.n_ubatch = 2048;   
        struct llama_context *embed_ctx = llama_new_context_with_model(embed_model, ctx_params);
        int dim = llama_n_embd(embed_model);

        // 2. Generate query embedding
        float *query_embd = generate_embedding(embed_ctx, embed_model, query);
        
        // 3. Free embedding model immediately to clear RAM for Generation
        llama_free(embed_ctx);
        llama_free_model(embed_model);

        if (!query_embd) {
            printf("[SYSTEM] Error generating query embedding.\n");
            continue;
        }

        // 4. Search SQLite Database
        float best_score = -1.0f;
        char best_text[CHUNK_SIZE + 1] = "";

        sqlite3_prepare_v2(db, "SELECT text, embedding FROM chunks;", -1, &stmt, NULL);
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            const unsigned char *text = sqlite3_column_text(stmt, 0);
            const float *db_embd = (const float *)sqlite3_column_blob(stmt, 1);
            
            float score = cosine_similarity(db_embd, query_embd, dim);
            if (score > best_score) {
                best_score = score;
                strncpy(best_text, (const char *)text, CHUNK_SIZE);
            }
        }
        sqlite3_finalize(stmt);
        free(query_embd);

        // 5. Generate Answer
        if (best_score > 0.40f) {
            generate_answer(best_text, query);
        } else {
            printf("\n[SYSTEM] No relevant information found in the document to answer your query. (Score: %.4f)\n", best_score);
        }
    }

    sqlite3_close(db);
    llama_backend_free();
    return 0;
}