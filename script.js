document.addEventListener('DOMContentLoaded', () => {
    const API_URL = 'http://localhost:8000';

    // ==========================================
    // Navigation Logic
    // ==========================================
    const navItems = document.querySelectorAll('.sidebar-nav .nav-item');
    const views = document.querySelectorAll('.view-content');

    navItems.forEach(item => {
        item.addEventListener('click', (e) => {
            const viewId = item.getAttribute('data-view');
            if (!viewId) return;

            e.preventDefault();

            navItems.forEach(nav => nav.classList.remove('active'));
            item.classList.add('active');

            views.forEach(view => {
                view.style.display = 'none';
                view.classList.remove('active');
            });

            const targetView = document.getElementById(`view-${viewId}`);
            if (targetView) {
                targetView.style.display = 'block';
                void targetView.offsetWidth; // trigger reflow
                targetView.classList.add('active');
            }

            // Load data dynamically based on view
            if (viewId === 'home') {
                loadDashboardData();
            } else if (viewId === 'visual-analytics') {
                loadAnalyticsData();
            }
        });
    });


    // ==========================================
    // Chat Logic
    // ==========================================
    const chatInput = document.getElementById('chat-input');
    const chatSend = document.getElementById('chat-send');
    const chatMessages = document.getElementById('chat-messages');

    if (chatInput && chatSend && chatMessages) {
        const appendMessage = (text, isUser) => {
            const msgWrapper = document.createElement('div');
            msgWrapper.style.display = 'flex';
            msgWrapper.style.gap = '16px';
            msgWrapper.style.maxWidth = '80%';

            if (isUser) {
                msgWrapper.style.alignSelf = 'flex-end';
                msgWrapper.style.flexDirection = 'row-reverse';
            }

            const avatar = document.createElement('div');
            avatar.style.width = '36px';
            avatar.style.height = '36px';
            avatar.style.borderRadius = '8px';
            avatar.style.display = 'flex';
            avatar.style.alignItems = 'center';
            avatar.style.justifyContent = 'center';
            avatar.style.flexShrink = '0';

            if (isUser) {
                avatar.style.background = '#e2e8f0';
                avatar.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#475569" stroke-width="2"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path><circle cx="12" cy="7" r="4"></circle></svg>`;
            } else {
                avatar.style.background = 'var(--primary-blue)';
                avatar.innerHTML = `<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" y1="15" x2="12" y2="3"></line></svg>`;
            }

            const textBox = document.createElement('div');
            textBox.style.padding = '16px';
            textBox.style.borderRadius = '12px';
            textBox.style.boxShadow = '0 1px 2px rgba(0,0,0,0.02)';

            if (isUser) {
                textBox.style.background = 'var(--primary-blue)';
                textBox.style.borderTopRightRadius = '4px';
                textBox.innerHTML = `<p style="font-size: 14px; line-height: 1.6; color: white; margin: 0;">${text}</p>`;
            } else {
                textBox.style.background = 'white';
                textBox.style.border = '1px solid var(--border-color)';
                textBox.style.borderTopLeftRadius = '4px';
                textBox.innerHTML = `<p style="font-size: 14px; line-height: 1.6; color: var(--text-main); margin: 0;">${text}</p>`;
            }

            msgWrapper.appendChild(avatar);
            msgWrapper.appendChild(textBox);
            chatMessages.appendChild(msgWrapper);
            chatMessages.scrollTop = chatMessages.scrollHeight;
        };

        const handleSend = async () => {
            const text = chatInput.value.trim();
            if (!text) return;

            appendMessage(text, true);
            chatInput.value = '';

            try {
                const response = await fetch(`${API_URL}/chat`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message: text })
                });
                
                const data = await response.json();
                appendMessage(data.response, false);
            } catch (error) {
                appendMessage("Error communicating with AI...", false);
            }
        };

        chatSend.addEventListener('click', handleSend);
        chatInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') handleSend();
        });
    }

    // ==========================================
    // Image Upload & Analyze Logic
    // ==========================================
    const fileUploadInput = document.getElementById('file-upload-input');
    const scanPreviewImage = document.getElementById('scan-preview-image');
    const newScanForm = document.getElementById('new-scan-form');
    
    let currentUploadedFile = null;

    if (fileUploadInput && scanPreviewImage) {
        fileUploadInput.addEventListener('change', function (e) {
            currentUploadedFile = e.target.files[0];
            if (currentUploadedFile) {
                const reader = new FileReader();
                reader.onload = function (event) {
                    scanPreviewImage.src = event.target.result;
                }
                reader.readAsDataURL(currentUploadedFile);
            }
        });
    }

    if (newScanForm) {
        newScanForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            if (!currentUploadedFile) {
                alert("Please select an image file first.");
                return;
            }

            // Update UI status
            document.getElementById('result-status').innerText = "Processing...";
            document.getElementById('analyze-btn').innerText = "Running...";
            document.getElementById('analyze-btn').disabled = true;

            const formData = new FormData();
            formData.append("file", currentUploadedFile);
            formData.append("name", document.getElementById('patient-name').value);
            formData.append("age", document.getElementById('patient-age').value);
            formData.append("gender", document.getElementById('patient-gender').value);
            formData.append("stress", document.getElementById('patient-stress').value);
            formData.append("sleep", document.getElementById('patient-sleep').value);
            formData.append("diet", document.getElementById('patient-diet').value);
            formData.append("hair_loss_duration", document.getElementById('patient-duration').value);
            formData.append("family_history", document.getElementById('patient-family').value);
            formData.append("scalp_issues", document.getElementById('patient-scalp').value);

            try {
                const resp = await fetch(`${API_URL}/analyze`, {
                    method: 'POST',
                    body: formData
                });
                
                const data = await resp.json();
                
                // Set the heatmap overlay
                if(data.heatmap) {
                    scanPreviewImage.src = data.heatmap;
                }

                // Update text fields
                document.getElementById('result-disease').innerText = data.disease;
                document.getElementById('result-confidence').innerText = data.disease_confidence + '%';
                document.getElementById('result-status').innerText = "Analysis Complete";

                // Save latest to localStorage cache (optional redundancy)
                localStorage.setItem('latest_scan', JSON.stringify(data));

            } catch (err) {
                alert("Error running analysis.");
                document.getElementById('result-status').innerText = "Error";
            } finally {
                document.getElementById('analyze-btn').innerText = "Run AI Analysis";
                document.getElementById('analyze-btn').disabled = false;
            }
        });
    }

    // ==========================================
    // Fetch Dashboard & Scans
    // ==========================================
    async function loadDashboardData() {
        try {
            const resp = await fetch(`${API_URL}/scans`);
            const data = await resp.json();
            const scans = data.scans;

            const scansListContainer = document.querySelector('.scans-list');
            if(scansListContainer && scans.length > 0) {
                scansListContainer.innerHTML = '';
                // Take up to 3 recent
                scans.slice(0, 3).forEach(scan => {
                    scansListContainer.innerHTML += `
                        <div class="scan-item">
                            <img src="${scan.thumbnail || 'scan1.jpg'}" alt="Scan" class="scan-img">
                            <div class="scan-info">
                                <p class="scan-meta">ID: ${scan.id} <span class="dot">•</span> ${scan.timestamp || 'Just now'}</p>
                                <h4>${scan.disease}</h4>
                            </div>
                            <div class="scan-rating">
                                <span class="confidence-badge ${scan.disease_confidence > 80 ? 'success' : 'warning'}">${scan.disease_confidence}% Confidence</span>
                                <span class="grade">Clinical Grade</span>
                            </div>
                        </div>
                    `;
                });
            }
        } catch(e) {
            console.error("Could not fetch scans", e);
        }
    }

    async function loadAnalyticsData() {
        // Here you would also update charts and numbers visually across the analytics tabs based on /analytics
        try {
            const resp = await fetch(`${API_URL}/analytics`);
            const data = await resp.json();
            console.log("Analytics loaded:", data);
            // Example: Update a simple count stat if it existed
        } catch(e) {
            console.error("Could not fetch analytics", e);
        }
    }

    // Initial load
    loadDashboardData();
});
