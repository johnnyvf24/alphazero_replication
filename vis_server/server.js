const http = require('http');
const express = require('express');
const socketIo = require('socket.io');

async function initServer() {
    let { HOST, PORT } = process.env;

    HOST = HOST ? HOST : '127.0.0.1';
    PORT = PORT ? Number.parseInt(PORT) : 3000;

    const app = express();
    const server = http.createServer(app);
    const io = socketIo().listen(server);

    // express routes
    // serve static public files
    app.use(express.static('public'));

    // serve cytoscape.js
    app.use('/cytoscape', express.static('node_modules/cytoscape/dist'));
    app.use('/socket.io', express.static('node_modules/socket.io/client-dist'));

    // socket server routes
    io.on('connection', (socket) => {
        console.log('new connection');
        socket.on('data', (data) => {
            io.emit('data', data);
        })

        socket.on('disconnect', () => {
            console.log('user disconnected');
        })
    })

    server.listen(PORT, HOST, () => {
        console.log(`Server running at http://${HOST}:${PORT}/`);
    });
}

initServer();
