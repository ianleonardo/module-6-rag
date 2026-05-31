document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const dbStatusBadge = document.getElementById('db-status-badge');
    const setupView = document.getElementById('setup-view');
    const chatView = document.getElementById('chat-view');
    const apiKeyWarning = document.getElementById('api-key-warning');
    const cohereKeyWarning = document.getElementById('cohere-key-warning');
    const btnIngest = document.getElementById('btn-ingest');
    const btnReingest = document.getElementById('btn-reingest');
    const btnClearChat = document.getElementById('btn-clear-chat');
    const ingestSpinner = document.getElementById('ingest-spinner');
    const ingestProgressMsg = document.getElementById('ingest-progress-msg');
    
    const chatForm = document.getElementById('chat-form');
    const userInput = document.getElementById('user-input');
    const chatMessages = document.getElementById('chat-messages');
    const typingIndicator = document.getElementById('typing-indicator');
    
    const selectEmbedding = document.getElementById('select-embedding');
    const selectGeneration = document.getElementById('select-generation');
    const valThreshold = document.getElementById('val-threshold');
    const inputThreshold = document.getElementById('input-threshold');
    const sourcesList = document.getElementById('sources-list');
    const docList = document.getElementById('doc-list');
    
    // Tab switching elements
    const tabChat = document.getElementById('tab-chat');
    const tabTrace = document.getElementById('tab-trace');
    const tabEvaluate = document.getElementById('tab-evaluate');
    const contentChat = document.getElementById('content-chat');
    const contentTrace = document.getElementById('content-trace');
    const contentEvaluate = document.getElementById('content-evaluate');
    const traceTimeline = document.getElementById('trace-timeline');

    // Evaluation elements
    const evalEmptyState = document.getElementById('eval-empty-state');
    const evalProgressContainer = document.getElementById('eval-progress-container');
    const evalProgressBar = document.getElementById('eval-progress-bar');
    const evalProgressStatus = document.getElementById('eval-progress-status');
    const evalResultsContainer = document.getElementById('eval-results-container');
    const scoreFaithfulness = document.getElementById('score-faithfulness');
    const scoreRelevancy = document.getElementById('score-relevancy');
    const scorePrecision = document.getElementById('score-precision');
    const scoreRecall = document.getElementById('score-recall');
    const evalWeaknessCard = document.getElementById('eval-weakness-card');
    const evalWeaknessText = document.getElementById('eval-weakness-text');
    const evalTableBody = document.getElementById('eval-table-body');

    // Debounce timer for slider
    let thresholdTimer;
    let evalPollInterval = null;

    // Load initial system status and clear history
    checkStatus(true);
    checkEvaluationStatus(false);
    fetch('/api/clear_history', { method: 'POST' }).catch(err => console.error(err));

    // Event listeners
    btnIngest.addEventListener('click', () => runIngestion());
    btnReingest.addEventListener('click', () => {
        if (confirm("Are you sure you want to re-index both PDF guides? This will clear the active ChromaDB collection and rebuild it.")) {
            runIngestion();
        }
    });
    btnClearChat.addEventListener('click', () => clearChatSession());

    chatForm.addEventListener('submit', (e) => {
        e.preventDefault();
        sendMessage();
    });

    selectEmbedding.addEventListener('change', () => saveConfig());
    selectGeneration.addEventListener('change', () => saveConfig());
    
    inputThreshold.addEventListener('input', () => {
        valThreshold.textContent = inputThreshold.value;
        
        clearTimeout(thresholdTimer);
        thresholdTimer = setTimeout(() => {
            saveConfig();
        }, 400);
    });

    // Tab switching
    tabChat.addEventListener('click', () => {
        tabChat.classList.add('active');
        tabTrace.classList.remove('active');
        tabEvaluate.classList.remove('active');
        contentChat.classList.remove('hidden');
        contentTrace.classList.add('hidden');
        contentEvaluate.classList.add('hidden');
    });

    tabTrace.addEventListener('click', () => {
        tabTrace.classList.add('active');
        tabChat.classList.remove('active');
        tabEvaluate.classList.remove('active');
        contentTrace.classList.remove('hidden');
        contentChat.classList.add('hidden');
        contentEvaluate.classList.add('hidden');
    });

    tabEvaluate.addEventListener('click', () => {
        tabEvaluate.classList.add('active');
        tabChat.classList.remove('active');
        tabTrace.classList.remove('active');
        contentEvaluate.classList.remove('hidden');
        contentChat.classList.add('hidden');
        contentTrace.classList.add('hidden');
        // Fetch current evaluation status when switching to the tab
        checkEvaluationStatus(false);
    });

    // Run evaluation button listener (both empty state and table reload)
    document.querySelectorAll('.btn-run-eval').forEach(btn => {
        btn.addEventListener('click', () => startEvaluation());
    });

    // Helper functions
    async function checkStatus(populateOptions = false) {
        updateBadge('loading', 'Checking status...');
        try {
            const res = await fetch('/api/status');
            const data = await res.json();
            
            // Database status badge
            if (data.status === 'ready') {
                updateBadge('online', 'Database Ready');
                setupView.classList.add('hidden');
                chatView.classList.remove('hidden');
            } else {
                updateBadge('offline', 'Database Empty');
                setupView.classList.remove('hidden');
                chatView.classList.add('hidden');
            }

            // Document status checklist
            if (data.documents) {
                renderDocList(data.documents);
            }

            // API key warnings
            const activeEmb = data.config ? data.config.embedding_model : '';
            const activeGen = data.config ? data.config.generation_model : '';
            const needsApiKey = isGeminiModel(activeEmb) || isGeminiModel(activeGen);
            
            if (needsApiKey && !data.has_api_key) {
                apiKeyWarning.classList.remove('hidden');
                btnIngest.disabled = true;
            } else {
                apiKeyWarning.classList.add('hidden');
                btnIngest.disabled = false;
            }

            // Cohere Reranker warning
            if (data.has_cohere_key) {
                cohereKeyWarning.classList.add('hidden');
            } else {
                cohereKeyWarning.classList.remove('hidden');
            }

            // Populate selectors if requested
            if (populateOptions && data.config) {
                populateDropdown(selectEmbedding, data.config.embedding_model_options, data.config.embedding_model);
                populateDropdown(selectGeneration, data.config.generation_model_options, data.config.generation_model);
                
                inputThreshold.value = data.config.distance_threshold;
                valThreshold.textContent = data.config.distance_threshold;
            }
        } catch (err) {
            console.error('Error fetching status:', err);
            updateBadge('offline', 'Server Offline');
        }
    }

    function renderDocList(documents) {
        docList.innerHTML = '';
        documents.forEach(doc => {
            const docItem = document.createElement('div');
            docItem.className = 'doc-item';
            
            const dot = document.createElement('div');
            dot.className = `doc-status-dot ${doc.ingested ? 'doc-ingested' : 'doc-missing'}`;
            
            const name = document.createElement('span');
            name.className = 'doc-name';
            name.textContent = doc.filename;
            name.title = doc.filename;
            
            docItem.appendChild(dot);
            docItem.appendChild(name);
            docList.appendChild(docItem);
        });
    }

    function populateDropdown(selectElement, optionsList, activeValue) {
        selectElement.innerHTML = '';
        if (!optionsList) return;
        
        optionsList.forEach(opt => {
            const option = document.createElement('option');
            option.value = opt.value;
            option.textContent = opt.name;
            if (opt.value === activeValue) {
                option.selected = true;
            }
            selectElement.appendChild(option);
        });
    }

    async function saveConfig() {
        const payload = {
            embedding_model: selectEmbedding.value,
            generation_model: selectGeneration.value,
            distance_threshold: parseFloat(inputThreshold.value)
        };

        try {
            updateBadge('loading', 'Saving config...');
            const res = await fetch('/api/config', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const data = await res.json();
            
            if (res.ok) {
                checkStatus(false);
            } else {
                alert(`Error saving configuration: ${data.detail || 'Unknown error'}`);
                checkStatus(true);
            }
        } catch (err) {
            console.error('Error saving config:', err);
            alert('Failed to connect to server to update config.');
            checkStatus(true);
        }
    }

    async function runIngestion() {
        btnIngest.disabled = true;
        btnReingest.disabled = true;
        ingestSpinner.classList.remove('hidden');
        ingestProgressMsg.textContent = 'Parsing guides & writing vectors... (Takes a minute)';
        updateBadge('loading', 'Ingesting...');

        try {
            const res = await fetch('/api/ingest', { method: 'POST' });
            const data = await res.json();
            
            if (res.ok && data.status === 'success') {
                ingestProgressMsg.textContent = 'All guides ingested successfully!';
                setTimeout(() => {
                    checkStatus(false);
                    btnReingest.disabled = false;
                }, 1000);
            } else {
                ingestProgressMsg.textContent = `Error: ${data.detail || 'Failed to ingest'}`;
                updateBadge('offline', 'Ingestion Failed');
                btnIngest.disabled = false;
                btnReingest.disabled = false;
            }
        } catch (err) {
            console.error('Error during ingestion:', err);
            ingestProgressMsg.textContent = 'Error: Connection lost or request timed out.';
            updateBadge('offline', 'Error');
            btnIngest.disabled = false;
            btnReingest.disabled = false;
        } finally {
            ingestSpinner.classList.add('hidden');
        }
    }

    async function sendMessage() {
        const text = userInput.value.trim();
        if (!text) return;

        userInput.value = '';
        appendMessage('user', text);
        
        typingIndicator.classList.remove('hidden');
        chatMessages.scrollTop = chatMessages.scrollHeight;

        try {
            const res = await fetch('/api/query', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: text })
            });
            const data = await res.json();
            
            typingIndicator.classList.add('hidden');

            if (res.ok) {
                const type = data.guardrailed ? 'guardrail' : 'assistant';
                appendMessage(type, data.answer);
                
                // Show RAG inspection source list
                displaySources(data.source_chunks);
                
                // Render visual Trace timeline
                displayTrace(data.trace);
            } else {
                appendMessage('guardrail', `Error: ${data.detail || 'An error occurred.'}`);
            }
        } catch (err) {
            console.error(err);
            typingIndicator.classList.add('hidden');
            appendMessage('guardrail', 'Network error. Could not reach assistant.');
        }
        
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function appendMessage(sender, text) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}-message`;
        
        const bubble = document.createElement('div');
        bubble.className = 'message-bubble';
        
        let htmlContent = text
            .replace(/\n/g, '<br>')
            .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
            .replace(/\*(.*?)\*/g, '<em>$1</em>');
            
        bubble.innerHTML = `<p>${htmlContent}</p>`;
        
        if (sender === 'guardrail') {
            const label = document.createElement('div');
            label.style.fontSize = '0.7rem';
            label.style.fontWeight = 'bold';
            label.style.textTransform = 'uppercase';
            label.style.marginBottom = '4px';
            label.style.opacity = '0.8';
            label.innerHTML = '🛡️ Guardrail Blocked / Alert';
            bubble.insertBefore(label, bubble.firstChild);
        }

        messageDiv.appendChild(bubble);
        chatMessages.appendChild(messageDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function displaySources(sources) {
        sourcesList.innerHTML = '';
        
        if (!sources || sources.length === 0) {
            sourcesList.innerHTML = '<div class="empty-sources">No source segments retrieved for this query.</div>';
            return;
        }

        sources.forEach((source, index) => {
            const sourceItem = document.createElement('div');
            sourceItem.className = 'source-item';
            
            const header = document.createElement('div');
            header.className = 'source-header';
            
            // Format title
            let sourceTitle = `Segment ${index + 1} (${source.source || 'Unknown'}`;
            if (source.page && source.page > 0) {
                sourceTitle += `, Page ${source.page}`;
            }
            sourceTitle += `)`;
            
            // Format score suffix
            let scoreStr = '';
            if (source.is_web) {
                scoreStr = 'Web Search';
            } else if (source.rerank_score !== undefined) {
                scoreStr = `rerank: ${source.rerank_score.toFixed(4)}`;
            } else {
                scoreStr = `dist: ${source.distance.toFixed(4)}`;
            }
            
            header.innerHTML = `
                <span>${sourceTitle}</span>
                <span class="source-dist">${scoreStr}</span>
            `;
            
            const textContent = document.createElement('div');
            textContent.className = 'source-text';
            textContent.textContent = source.text;
            
            sourceItem.appendChild(header);
            sourceItem.appendChild(textContent);
            
            sourceItem.addEventListener('click', () => {
                sourceItem.classList.toggle('expanded');
            });
            
            sourcesList.appendChild(sourceItem);
        });
    }

    function displayTrace(traceLogs) {
        traceTimeline.innerHTML = '';
        
        if (!traceLogs || traceLogs.length === 0) {
            traceTimeline.innerHTML = '<div class="empty-trace">No trace logs for this query.</div>';
            return;
        }
        
        traceLogs.forEach(log => {
            const stepDiv = document.createElement('div');
            stepDiv.className = `trace-step trace-${log.type.toLowerCase()}`;
            
            const badge = document.createElement('div');
            badge.className = 'trace-badge';
            badge.textContent = log.type[0]; // R, A, or O
            
            const card = document.createElement('div');
            card.className = 'trace-card';
            
            const meta = document.createElement('div');
            meta.className = 'trace-meta';
            meta.textContent = log.type;
            
            const msg = document.createElement('div');
            msg.className = 'trace-msg';
            msg.innerHTML = formatTraceMessage(log.message);
            
            card.appendChild(meta);
            card.appendChild(msg);
            stepDiv.appendChild(badge);
            stepDiv.appendChild(card);
            traceTimeline.appendChild(stepDiv);
        });
    }

    function formatTraceMessage(message) {
        return message
            .replace(/'([^']+)'/g, '<code>$1</code>') // highlight strings
            .replace(/\b(0\.\d{2,4})\b/g, '<strong>$1</strong>'); // bold score thresholds
    }

    function updateBadge(type, text) {
        dbStatusBadge.className = 'header-status';
        const dot = dbStatusBadge.querySelector('.status-dot');
        const textSpan = dbStatusBadge.querySelector('.status-text');
        
        dot.className = `status-dot status-${type}`;
        textSpan.textContent = text;
    }

    function isGeminiModel(modelName) {
        if (!modelName) return false;
        return modelName.startsWith('models/') || modelName.toLowerCase().includes('gemini');
    }

    async function clearChatSession() {
        try {
            const res = await fetch('/api/clear_history', { method: 'POST' });
            if (res.ok) {
                // Clear UI chat bubbles except system welcome message
                chatMessages.innerHTML = `
                    <div class="message system-message">
                        <div class="message-bubble">
                            <p>Welcome! Ask me any question about the **MAS E-Payments User Protection Guidelines**. Check the **Execution Trace** tab to inspect the RAG reasoning pipeline (Query Rewriting, Reranking & Web Grounding).</p>
                        </div>
                    </div>
                `;
                // Clear trace tab
                traceTimeline.innerHTML = `
                    <div class="empty-trace">
                        No query run yet. Ask a question to view the step-by-step trace timeline (Reasoning, Actions, and Observations).
                    </div>
                `;
                // Clear sources section
                sourcesList.innerHTML = `
                    <div class="empty-sources">
                        No query run yet. Ask a question to inspect retrieved text segments from local PDFs or Web groundings.
                    </div>
                `;
            } else {
                console.error("Failed to clear backend chat history.");
            }
        } catch (err) {
            console.error("Error clearing chat session:", err);
        }
    }

    async function startEvaluation() {
        document.querySelectorAll('.btn-run-eval').forEach(btn => btn.disabled = true);
        
        try {
            const res = await fetch('/api/evaluate/run', { method: 'POST' });
            const data = await res.json();
            
            if (res.ok) {
                evalEmptyState.classList.add('hidden');
                evalResultsContainer.classList.add('hidden');
                evalProgressContainer.classList.remove('hidden');
                evalProgressBar.style.width = '0%';
                evalProgressStatus.textContent = 'Initializing evaluation...';
                
                if (evalPollInterval) clearInterval(evalPollInterval);
                evalPollInterval = setInterval(() => {
                    checkEvaluationStatus(true);
                }, 1500);
            } else {
                alert(`Error starting evaluation: ${data.detail || 'Unknown error'}`);
                document.querySelectorAll('.btn-run-eval').forEach(btn => btn.disabled = false);
            }
        } catch (err) {
            console.error('Error starting evaluation:', err);
            alert('Failed to connect to server to start evaluation.');
            document.querySelectorAll('.btn-run-eval').forEach(btn => btn.disabled = false);
        }
    }

    async function checkEvaluationStatus(isPolling = false) {
        try {
            const res = await fetch('/api/evaluate/status');
            const data = await res.json();
            
            if (!res.ok) {
                console.error('Failed to fetch evaluation status');
                return;
            }
            
            if (data.status === 'running') {
                evalEmptyState.classList.add('hidden');
                evalResultsContainer.classList.add('hidden');
                evalProgressContainer.classList.remove('hidden');
                
                const curr = data.current_question || 0;
                const tot = data.total_questions || 10;
                const pct = Math.round((curr / tot) * 100);
                evalProgressBar.style.width = `${pct}%`;
                
                if (curr === 0) {
                    evalProgressStatus.textContent = `Running RAG queries on 10 golden questions...`;
                } else if (curr < tot) {
                    evalProgressStatus.textContent = `Running query ${curr} of ${tot}...`;
                } else {
                    evalProgressStatus.textContent = `Computing Ragas metrics (Faithfulness, Relevancy, Precision, Recall)...`;
                }
                
                if (!isPolling && !evalPollInterval) {
                    evalPollInterval = setInterval(() => {
                        checkEvaluationStatus(true);
                    }, 1500);
                }
                
                document.querySelectorAll('.btn-run-eval').forEach(btn => btn.disabled = true);
                
            } else if (data.status === 'completed') {
                if (evalPollInterval) {
                    clearInterval(evalPollInterval);
                    evalPollInterval = null;
                }
                
                document.querySelectorAll('.btn-run-eval').forEach(btn => btn.disabled = false);
                
                if (data.results) {
                    evalEmptyState.classList.add('hidden');
                    evalProgressContainer.classList.add('hidden');
                    evalResultsContainer.classList.remove('hidden');
                    renderEvaluationResults(data.results);
                } else {
                    evalEmptyState.classList.remove('hidden');
                    evalProgressContainer.classList.add('hidden');
                    evalResultsContainer.classList.add('hidden');
                }
                
            } else if (data.status === 'failed') {
                if (evalPollInterval) {
                    clearInterval(evalPollInterval);
                    evalPollInterval = null;
                }
                document.querySelectorAll('.btn-run-eval').forEach(btn => btn.disabled = false);
                
                evalEmptyState.classList.remove('hidden');
                evalProgressContainer.classList.add('hidden');
                evalResultsContainer.classList.add('hidden');
                alert(`Evaluation failed: ${data.error || 'Unknown error'}`);
                
            } else {
                if (evalPollInterval) {
                    clearInterval(evalPollInterval);
                    evalPollInterval = null;
                }
                document.querySelectorAll('.btn-run-eval').forEach(btn => btn.disabled = false);
                
                evalEmptyState.classList.remove('hidden');
                evalProgressContainer.classList.add('hidden');
                evalResultsContainer.classList.add('hidden');
            }
        } catch (err) {
            console.error('Error checking evaluation status:', err);
        }
    }

    function renderEvaluationResults(results) {
        const scores = results.scores || {};
        
        const formatScore = (val) => {
            if (val === undefined || val === null) return '-';
            const num = parseFloat(val);
            return num.toFixed(2);
        };
        
        const setScoreColor = (el, val) => {
            if (val === undefined || val === null) {
                el.style.color = 'var(--text-muted)';
                return;
            }
            const num = parseFloat(val);
            if (num >= 0.8) {
                el.style.color = 'var(--success)';
            } else if (num >= 0.5) {
                el.style.color = 'var(--warning)';
            } else {
                el.style.color = 'var(--error)';
            }
        };

        scoreFaithfulness.textContent = formatScore(scores.faithfulness);
        setScoreColor(scoreFaithfulness, scores.faithfulness);
        
        scoreRelevancy.textContent = formatScore(scores.answer_relevancy);
        setScoreColor(scoreRelevancy, scores.answer_relevancy);
        
        scorePrecision.textContent = formatScore(scores.context_precision);
        setScoreColor(scorePrecision, scores.context_precision);
        
        scoreRecall.textContent = formatScore(scores.context_recall);
        setScoreColor(scoreRecall, scores.context_recall);

        const metrics = [
            { name: 'Faithfulness', value: scores.faithfulness || 0, id: 'faithfulness' },
            { name: 'Answer Relevancy', value: scores.answer_relevancy || 0, id: 'answer_relevancy' },
            { name: 'Context Precision', value: scores.context_precision || 0, id: 'context_precision' },
            { name: 'Context Recall', value: scores.context_recall || 0, id: 'context_recall' }
        ];
        
        let weakest = metrics[0];
        for (let i = 1; i < metrics.length; i++) {
            if (metrics[i].value < weakest.value) {
                weakest = metrics[i];
            }
        }
        
        let weaknessAnalysis = '';
        let recommendation = '';
        
        if (weakest.id === 'faithfulness') {
            weaknessAnalysis = `<strong>Faithfulness (${(weakest.value).toFixed(2)}) is your weakest metric.</strong> This indicates that the assistant is generating answers containing statements or facts that are not fully supported by the retrieved document chunks (hallucinations).`;
            recommendation = `<strong>Next Recommended Investment:</strong> Adjust the generator's system prompt instructions to strictly forbid any external assumptions. Reduce the LLM generation temperature to 0.0 (if not already), or implement a self-consistency/critique step that verifies every claims sentence against the source context before rendering the final output.`;
        } else if (weakest.id === 'answer_relevancy') {
            weaknessAnalysis = `<strong>Answer Relevancy (${(weakest.value).toFixed(2)}) is your weakest metric.</strong> This means the generated answers are not directly or concisely addressing the user's specific questions, or are filled with redundant and irrelevant filler content.`;
            recommendation = `<strong>Next Recommended Investment:</strong> Refine the prompt template passed to the generator to demand direct, question-focused answers. You can also improve the query-rewriting model to produce better formatted and targeted sub-queries that match the user's immediate technical question.`;
        } else if (weakest.id === 'context_precision') {
            weaknessAnalysis = `<strong>Context Precision (${(weakest.value).toFixed(2)}) is your weakest metric.</strong> This indicates that the retrieved document chunks contain too much noise or irrelevant info, meaning that high-relevance chunks are not consistently ranked at the very top.`;
            recommendation = `<strong>Next Recommended Investment:</strong> Fine-tune the Cohere Reranker settings by increasing the number of initial retrieve chunks (e.g. retrieve top-10 then rerank to top-3) or increase the minimum similarity score cutoff to discard low-confidence matches.`;
        } else {
            weaknessAnalysis = `<strong>Context Recall (${(weakest.value).toFixed(2)}) is your weakest metric.</strong> This means the retriever is failing to locate the specific sections in the documents that contain the ground truth answers.`;
            recommendation = `<strong>Next Recommended Investment:</strong> Experiment with different chunk sizes (e.g. 500-800 characters) and overlap amounts. Check if the embedding model handles regulatory and financial terminology well, or implement hybrid search combining vector retrieval with BM25 keyword matching for exact legal/financial terms.`;
        }
        
        evalWeaknessText.innerHTML = `${weaknessAnalysis}<br><br>${recommendation}`;

        evalTableBody.innerHTML = '';
        const questions = results.questions || [];
        
        questions.forEach(item => {
            const row = document.createElement('tr');
            row.style.borderBottom = '1px solid rgba(255, 255, 255, 0.05)';
            
            const scoreCell = (val) => {
                if (val === undefined || val === null) return '<td style="padding: 8px 12px; text-align: center; color: var(--text-muted); font-family: var(--font-mono);">-</td>';
                const num = parseFloat(val);
                let colorClass = 'color: var(--text-primary)';
                if (num >= 0.8) {
                    colorClass = 'color: var(--success); font-weight: 600;';
                } else if (num >= 0.5) {
                    colorClass = 'color: var(--warning);';
                } else {
                    colorClass = 'color: var(--error);';
                }
                return `<td style="padding: 8px 12px; text-align: center; ${colorClass} font-family: var(--font-mono);">${num.toFixed(2)}</td>`;
            };

            row.innerHTML = `
                <td style="padding: 8px 12px; text-align: center; font-weight: 500; color: var(--text-muted);">${item.id}</td>
                <td style="padding: 8px 12px; font-weight: 500; color: var(--text-primary); max-width: 320px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;" title="${item.question}">${item.question}</td>
                ${scoreCell(item.scores.faithfulness)}
                ${scoreCell(item.scores.answer_relevancy)}
                ${scoreCell(item.scores.context_precision)}
                ${scoreCell(item.scores.context_recall)}
                <td style="padding: 8px 12px; text-align: center;">
                    <button class="btn btn-secondary btn-detail-toggle" data-id="${item.id}" style="padding: 4px 8px; font-size: 0.65rem; display: inline-block; width: auto;">Show</button>
                </td>
            `;
            
            evalTableBody.appendChild(row);
            
            const detailsRow = document.createElement('tr');
            detailsRow.id = `eval-details-${item.id}`;
            detailsRow.className = 'eval-details-row hidden';
            
            const detailsTd = document.createElement('td');
            detailsTd.colSpan = 7;
            detailsTd.style.padding = '16px';
            detailsTd.style.background = 'rgba(0, 0, 0, 0.3)';
            detailsTd.style.borderBottom = '1px solid var(--border-color)';
            
            const contextsHtml = item.contexts && item.contexts.length > 0 
                ? item.contexts.map((ctx, idx) => `
                    <div style="background: rgba(255,255,255,0.01); border: 1px solid rgba(255,255,255,0.04); padding: 8px 12px; border-radius: 4px; font-size: 0.72rem; line-height: 1.4; color: var(--text-secondary); margin-bottom: 6px;">
                        <strong style="color: var(--text-muted); font-size: 0.65rem; display: block; margin-bottom: 4px; text-transform: uppercase;">Context ${idx + 1}</strong>
                        ${ctx}
                    </div>
                `).join('')
                : `<p style="color: var(--text-muted); font-style: italic; font-size: 0.72rem;">No context retrieved.</p>`;
            
            detailsTd.innerHTML = `
                <div style="display: flex; flex-direction: column; gap: 16px; text-align: left;">
                    <div>
                        <div style="font-weight: 700; color: var(--primary); font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 4px;">Generated Answer</div>
                        <div style="font-size: 0.78rem; line-height: 1.5; color: var(--text-primary); white-space: pre-line;">${item.answer}</div>
                    </div>
                    <div>
                        <div style="font-weight: 700; color: var(--success); font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 4px;">Ground Truth Reference</div>
                        <div style="font-size: 0.78rem; line-height: 1.5; color: var(--text-primary); white-space: pre-line;">${item.ground_truth}</div>
                    </div>
                    <div>
                        <div style="font-weight: 700; color: var(--secondary); font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px;">Retrieved Source Contexts</div>
                        <div style="display: flex; flex-direction: column; gap: 8px;">
                            ${contextsHtml}
                        </div>
                    </div>
                </div>
            `;
            
            detailsRow.appendChild(detailsTd);
            evalTableBody.appendChild(detailsRow);
            
            const btnToggle = row.querySelector('.btn-detail-toggle');
            btnToggle.addEventListener('click', () => {
                const isHidden = detailsRow.classList.contains('hidden');
                if (isHidden) {
                    detailsRow.classList.remove('hidden');
                    btnToggle.textContent = 'Hide';
                    btnToggle.style.background = 'rgba(255, 255, 255, 0.15)';
                    btnToggle.style.color = 'white';
                } else {
                    detailsRow.classList.add('hidden');
                    btnToggle.textContent = 'Show';
                    btnToggle.style.background = 'rgba(255, 255, 255, 0.04)';
                    btnToggle.style.color = 'var(--text-secondary)';
                }
            });
        });
    }
});
