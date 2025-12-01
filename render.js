import puppeteer from 'puppeteer';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { execSync } from 'child_process';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Configuration
const config = {
    width: 1920,
    height: 1080,
    fps: 30,
    duration: 10, // seconds
    outputDir: path.join(__dirname, 'frames'),
    outputVideo: path.join(__dirname, 'output.mp4'),
    htmlFile: path.join(__dirname, 'renderer.html')
};

// Calculate total frames
const totalFrames = config.fps * config.duration;

async function renderVideo() {
    console.log('Starting video rendering...');
    console.log(`Resolution: ${config.width}x${config.height}`);
    console.log(`FPS: ${config.fps}`);
    console.log(`Duration: ${config.duration}s`);
    console.log(`Total frames: ${totalFrames}`);

    // Create frames directory
    if (!fs.existsSync(config.outputDir)) {
        fs.mkdirSync(config.outputDir, { recursive: true });
    } else {
        // Clean existing frames
        const files = fs.readdirSync(config.outputDir);
        files.forEach(file => {
            fs.unlinkSync(path.join(config.outputDir, file));
        });
    }

    // Launch browser
    console.log('Launching browser...');
    const browser = await puppeteer.launch({
        headless: true,
        args: [
            '--no-sandbox',
            '--disable-setuid-sandbox',
            '--disable-web-security',
            '--disable-features=IsolateOrigins,site-per-process'
        ]
    });

    try {
        const page = await browser.newPage();
        await page.setViewport({ width: config.width, height: config.height });

        // Load the renderer HTML
        const htmlPath = `file://${config.htmlFile}`;
        console.log(`Loading ${htmlPath}...`);
        await page.goto(htmlPath, { waitUntil: 'networkidle0' });

        // Wait for scene to load
        console.log('Waiting for scene to load...');
        await page.evaluate(() => {
            return new Promise((resolve, reject) => {
                const timeout = setTimeout(() => {
                    reject(new Error('Scene loading timeout'));
                }, 300000); // 5 minutes timeout

                window.addEventListener('scene-loaded', () => {
                    clearTimeout(timeout);
                    resolve();
                }, { once: true });

                window.addEventListener('scene-error', (e) => {
                    clearTimeout(timeout);
                    reject(e.detail);
                }, { once: true });

                // Check if already loaded
                if (window.sceneReady) {
                    clearTimeout(timeout);
                    resolve();
                }
            });
        });

        console.log('Scene loaded! Starting frame capture...');

        // Wait a bit for everything to stabilize
        await page.waitForTimeout(1000);

        // Capture frames
        for (let frame = 0; frame < totalFrames; frame++) {
            const progress = frame / (totalFrames - 1);
            
            // Update camera position
            await page.evaluate((prog) => {
                window.updateCamera(prog);
            }, progress);

            // Render the frame
            await page.evaluate(() => {
                window.renderFrame();
            });

            // Wait for rendering to complete
            await page.waitForTimeout(50);

            // Capture screenshot
            const framePath = path.join(config.outputDir, `frame_${String(frame).padStart(6, '0')}.png`);
            await page.screenshot({
                path: framePath,
                type: 'png',
                clip: {
                    x: 0,
                    y: 0,
                    width: config.width,
                    height: config.height
                }
            });

            if ((frame + 1) % 30 === 0) {
                console.log(`Captured ${frame + 1}/${totalFrames} frames (${((frame + 1) / totalFrames * 100).toFixed(1)}%)`);
            }
        }

        console.log('All frames captured!');

    } finally {
        await browser.close();
    }

    // Compile video using FFmpeg
    console.log('Compiling video with FFmpeg...');
    const ffmpegCommand = `ffmpeg -y -r ${config.fps} -i "${path.join(config.outputDir, 'frame_%06d.png')}" -c:v libx264 -pix_fmt yuv420p -crf 18 -preset slow "${config.outputVideo}"`;
    
    try {
        execSync(ffmpegCommand, { stdio: 'inherit' });
        console.log(`\nVideo saved to: ${config.outputVideo}`);
        console.log('Done!');
    } catch (error) {
        console.error('FFmpeg error:', error.message);
        console.error('\nMake sure FFmpeg is installed:');
        console.error('  macOS: brew install ffmpeg');
        console.error('  Linux: sudo apt-get install ffmpeg');
        console.error('  Windows: Download from https://ffmpeg.org/download.html');
    }
}

// Run the renderer
renderVideo().catch(error => {
    console.error('Error:', error);
    process.exit(1);
});





