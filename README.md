# CJ Photo Guide Prototype

This is a mobile-first web prototype developed for **Construction Junction (CJ)**, a nonprofit reuse store. It is designed for on-site user testing tomorrow to determine whether real-time photography guidance can help employees (most with no professional photography training) take higher-quality product listing photos.

The application uses **TensorFlow.js** and the **COCO-SSD** model to run 100% local, offline-capable object detection and framing feedback directly inside mobile browsers (iOS Safari, iPad Safari, Android Chrome).

---

## 🚀 Key Features

- **100% Local Inference**: Runs object detection locally on-device. No cloud APIs, no network latency, and no background fees. Perfect for stores with weak WiFi.
- **Real-Time Framing Guidance**: Analyzes object size, centration, and boundary edges continuously (every 400ms) to deliver instructions:
  1. `⚠ Entire object is not visible` (bounding box touches any viewport edge)
  2. `⚠ Move farther away` (object occupies >80% height)
  3. `⚠ Move closer` (object occupies <35% height)
  4. `✅ Good framing` (centered and occupies 45%–75% height)
- **Target Objects**: Specially calibrated to identify `chair`, `couch` (sofa), `dining table` (table), `tv`, and `laptop`. Any other objects are smoothly guided as `Unknown Item`.
- **Research Mode**: Toggleable developer console showing real-time stats (Confidence, Coverage %, Centered Yes/No, Edge Touch Yes/No) for user-testing moderators.
- **PWA Ready**: Configured with a web app manifest, mobile meta viewport adjustments, apple-mobile-web-app-capable settings, and a service worker to support **Add to Home Screen** and full-screen standalone mode.
- **Physical Shutter Effect**: Brief flash animations when capturing frames, with a local thumbnail and listing preview in the capture gallery.

---

## 🛠️ Tech Stack

- **Framework**: React 19 + TypeScript + Vite
- **Styling**: Tailwind CSS v4
- **Animation**: Motion (Framer Motion v12)
- **Object Detection**: TensorFlow.js (`@tensorflow/tfjs`) + COCO-SSD (`@tensorflow-models/coco-ssd`)
- **Icons**: Lucide React

---

## 💻 Local Development Setup

To run this application locally on your computer:

### 1. Prerequisite
Ensure you have Node.js (version 18 or higher) installed.

### 2. Install Dependencies
In the root directory, run:
```bash
npm install
```

### 3. Start Development Server
Start the development server on your local machine:
```bash
npm run dev
```
The application will run on `http://localhost:3000`.

### 4. Testing on Physical Mobile Devices
To test the camera on your phone locally:
1. Ensure your phone and computer are connected to the **same WiFi network**.
2. Find your computer's local IP address (e.g. `192.168.1.50`).
3. Open your phone browser and go to `http://192.168.1.50:3000`.
4. Allow camera permissions and start testing!

---

## 📦 Production Build & Compilation

To build a optimized production bundle:
```bash
npm run build
```
Vite will output the static assets inside the `/dist` directory.

---

## ☁️ Vercel Deployment Instructions

Since this is a client-side Single Page Application (SPA) with zero server-side requirements, it can be deployed to **Vercel** for free in under 60 seconds:

### Method 1: Using Vercel CLI
1. Install Vercel CLI globally:
   ```bash
   npm install -g vercel
   ```
2. Run the deployment command from the project root:
   ```bash
   vercel
   ```
3. Follow the CLI prompts (Vercel will auto-detect the Vite project and configure the build command `npm run build` and output directory `dist` automatically).
4. Run `vercel --prod` to deploy to production.

### Method 2: Git Integration (Recommended)
1. Push this project code to your **GitHub**, **GitLab**, or **Bitbucket** repository.
2. Log in to your [Vercel Dashboard](https://vercel.com).
3. Click **Add New** > **Project**.
4. Import your repository from the Git list.
5. In the **Framework Preset**, select **Vite** (Vercel will auto-fill the build settings: Build Command `npm run build`, Output Directory `dist`).
6. Click **Deploy**. Your live mobile-friendly prototype URL is ready!
