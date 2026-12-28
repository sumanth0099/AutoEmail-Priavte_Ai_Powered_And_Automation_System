require("dotenv").config();

const {
    startAutomaticTaskWorker
} = require("./workers/automaticTaskWorker");

startAutomaticTaskWorker();