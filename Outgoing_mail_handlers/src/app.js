
require("dotenv").config();

const express = require("express");
const pool = require("./config/db");
const { processQueue } = require("./workers/outgoingWorker");

const app = express();

app.use(express.json());

// Health check
app.get("/health", async (req, res) => {
    try {
        await pool.query("SELECT 1");

        res.status(200).json({
            success: true,
            message: "Outgoing Messages Service is running",
            database: "Connected"
        });

    } catch (error) {
        res.status(500).json({
            success: false,
            message: "Database connection failed"
        });
    }
});

// Start Express server
const PORT = process.env.PORT || 5001;

app.listen(PORT, () => {
    console.log(`Outgoing Messages Service running on port ${PORT}`);

    // Automatically start queue worker
    processQueue();
});
