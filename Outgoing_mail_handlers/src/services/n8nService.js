
require("dotenv").config();

const API_BASE_URL = process.env.N8N_BASE_URL;

const API_PATHS = {
    SEND: process.env.N8N_SEND_EMAIL_PATH,
    REPLY: process.env.N8N_REPLY_EMAIL_PATH,
    DELETE: process.env.N8N_DELETE_EMAIL_PATH
};

async function callN8nAPI(action, payload) {
    const apiPath = API_PATHS[action];

    if (!API_BASE_URL || !apiPath) {
        throw new Error(`Missing n8n configuration for ${action}`);
    }

    const url = new URL(apiPath, API_BASE_URL);

    const controller = new AbortController();

    const timeout = setTimeout(
        () => controller.abort(),
        Number(process.env.N8N_API_TIMEOUT_MS || 30000)
    );

    try {
        const response = await fetch(url, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload),
            signal: controller.signal
        });

        const responseData = await response.json();

        if (!response.ok) {
            throw new Error(
                `n8n HTTP error: ${response.status}`
            );
        }

        if (
            responseData.status !== "Success" ||
            responseData.status_code !== 200
        ) {
            throw new Error(
                `n8n operation failed: ${JSON.stringify(responseData)}`
            );
        }

        return responseData;

    } finally {
        clearTimeout(timeout);
    }
}

module.exports = { callN8nAPI };
