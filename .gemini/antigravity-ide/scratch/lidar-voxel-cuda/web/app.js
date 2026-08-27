/* ==========================================================================
   LiDAR Point Cloud Voxel Downsampling (CUDA) - WebGL & Engine Application
   ========================================================================== */

document.addEventListener('DOMContentLoaded', () => {
  // ---------------------------------------------------------------------------
  // State & Configuration
  // ---------------------------------------------------------------------------
  const state = {
    numPoints: 250000,
    voxelSize: 0.15,
    noiseLevel: 0.02,
    preset: 'highway',
    viewMode: 'combined', // 'combined', 'raw', 'voxel'
    colorMap: 'height',   // 'height', 'distance', 'intensity', 'cuda_blocks'
    cudaMode: 'atomic',   // 'atomic', 'warp', 'cub'
    showGrid: true,
    showSolidVoxels: false,
    
    // Calculated runtime metrics
    rawPoints: [],
    voxelCentroids: [],
    voxelGridCells: new Map(),
    latencyMs: 0.82,
    compressionRatio: 0,
    throughputMpts: 0,
    speedup: 91.4,
  };

  // ---------------------------------------------------------------------------
  // Three.js Setup
  // ---------------------------------------------------------------------------
  const container = document.getElementById('viewport-container');
  const canvas = document.getElementById('three-canvas');

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x05070c);
  scene.fog = new THREE.FogExp2(0x05070c, 0.008);

  const camera = new THREE.PerspectiveCamera(55, container.clientWidth / container.clientHeight, 0.1, 200);
  camera.position.set(0, 12, -22);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setSize(container.clientWidth, container.clientHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.05;
  controls.target.set(0, 2, 15);
  controls.update();

  // Lighting
  const ambientLight = new THREE.AmbientLight(0xffffff, 0.4);
  scene.add(ambientLight);
  const dirLight = new THREE.DirectionalLight(0x00f2fe, 0.8);
  dirLight.position.set(20, 40, 20);
  scene.add(dirLight);

  // Scene Ground Reference Grid
  const gridHelper = new THREE.GridHelper(100, 50, 0x00f2fe, 0x1a2336);
  gridHelper.position.set(0, -0.05, 25);
  scene.add(gridHelper);

  // Ego Vehicle Model Visual Placeholder
  const egoCarGroup = new THREE.Group();
  const carBodyGeo = new THREE.BoxGeometry(1.8, 1.2, 4.2);
  const carBodyMat = new THREE.MeshStandardMaterial({ color: 0x121824, wireframe: true });
  const carBody = new THREE.Mesh(carBodyGeo, carBodyMat);
  carBody.position.set(0, 0.6, 0);
  egoCarGroup.add(carBody);

  // Roof LiDAR sensor dome
  const lidarGeo = new THREE.CylinderGeometry(0.2, 0.2, 0.3, 16);
  const lidarMat = new THREE.MeshBasicMaterial({ color: 0x00f2fe });
  const lidarMesh = new THREE.Mesh(lidarGeo, lidarMat);
  lidarMesh.position.set(0, 1.35, 0);
  egoCarGroup.add(lidarMesh);
  scene.add(egoCarGroup);

  // Particle Groups
  let rawPointCloudMesh = null;
  let voxelPointCloudMesh = null;
  let voxelGridWireframeGroup = new THREE.Group();
  scene.add(voxelGridWireframeGroup);

  let solidVoxelGroup = new THREE.Group();
  scene.add(solidVoxelGroup);

  // ---------------------------------------------------------------------------
  // Synthetic LiDAR Scene Generators
  // ---------------------------------------------------------------------------
  function generateLiDARPoints() {
    const points = [];
    const count = state.numPoints;
    const noise = state.noiseLevel;

    function rand(min, max) { return min + Math.random() * (max - min); }
    function gNoise() { return (Math.random() - 0.5) * noise * 2.0; }

    if (state.preset === 'highway') {
      // Road Plane
      const roadCount = Math.floor(count * 0.50);
      for (let i = 0; i < roadCount; i++) {
        points.push({
          x: rand(-18, 18) + gNoise(),
          y: gNoise(),
          z: rand(1, 60) + gNoise(),
          intensity: 0.2 + Math.random() * 0.3
        });
      }
      // Lead Vehicle ahead
      const carCount = Math.floor(count * 0.30);
      for (let i = 0; i < carCount; i++) {
        points.push({
          x: rand(-1.1, 1.1) + gNoise(),
          y: rand(0.2, 1.5) + gNoise(),
          z: rand(14, 18) + gNoise(),
          intensity: 0.95
        });
      }
      // Highway Guardrails & Trees
      const sideCount = count - roadCount - carCount;
      for (let i = 0; i < sideCount; i++) {
        const side = Math.random() > 0.5 ? 1 : -1;
        points.push({
          x: (side * rand(12, 22)) + gNoise(),
          y: rand(0, 8) + gNoise(),
          z: rand(0, 65) + gNoise(),
          intensity: Math.random()
        });
      }
    } else if (state.preset === 'intersection') {
      // Road & Crosswalk
      for (let i = 0; i < count * 0.45; i++) {
        points.push({
          x: rand(-25, 25) + gNoise(),
          y: gNoise(),
          z: rand(-10, 45) + gNoise(),
          intensity: 0.3
        });
      }
      // 2 Vehicles
      for (let i = 0; i < count * 0.35; i++) {
        const v = Math.random() > 0.5;
        const cx = v ? -6 : 8;
        const cz = v ? 12 : 25;
        points.push({
          x: cx + rand(-1.2, 1.2) + gNoise(),
          y: rand(0.2, 1.6) + gNoise(),
          z: cz + rand(-2.0, 2.0) + gNoise(),
          intensity: 0.9
        });
      }
      // Buildings
      for (let i = 0; i < count * 0.20; i++) {
        const side = Math.random() > 0.5 ? 1 : -1;
        points.push({
          x: (side * rand(18, 30)) + gNoise(),
          y: rand(0, 14) + gNoise(),
          z: rand(-5, 45) + gNoise(),
          intensity: 0.6
        });
      }
    } else {
      // Generic obstacle scene
      for (let i = 0; i < count; i++) {
        points.push({
          x: rand(-25, 25) + gNoise(),
          y: Math.max(0, Math.sin(i * 0.01) * 3 + rand(-0.2, 0.2)),
          z: rand(2, 50) + gNoise(),
          intensity: Math.random()
        });
      }
    }

    state.rawPoints = points;
  }

  // ---------------------------------------------------------------------------
  // Voxel Downsampling Engine Algorithm
  // ---------------------------------------------------------------------------
  function performVoxelDownsampling() {
    const t0 = performance.now();
    const vs = state.voxelSize;
    const invVs = 1.0 / vs;

    const grid = new Map();

    for (let i = 0; i < state.rawPoints.length; i++) {
      const p = state.rawPoints[i];
      const gx = Math.floor(p.x * invVs);
      const gy = Math.floor(p.y * invVs);
      const gz = Math.floor(p.z * invVs);

      const key = `${gx}_${gy}_${gz}`;

      let cell = grid.get(key);
      if (!cell) {
        cell = { sumX: 0, sumY: 0, sumZ: 0, sumInt: 0, count: 0, gx, gy, gz };
        grid.set(key, cell);
      }
      cell.sumX += p.x;
      cell.sumY += p.y;
      cell.sumZ += p.z;
      cell.sumInt += p.intensity;
      cell.count += 1;
    }

    const centroids = [];
    grid.forEach((cell) => {
      if (cell.count > 0) {
        const invC = 1.0 / cell.count;
        centroids.push({
          x: cell.sumX * invC,
          y: cell.sumY * invC,
          z: cell.sumZ * invC,
          intensity: cell.sumInt * invC,
          gx: cell.gx,
          gy: cell.gy,
          gz: cell.gz,
          count: cell.count
        });
      }
    });

    const t1 = performance.now();

    state.voxelCentroids = centroids;
    state.voxelGridCells = grid;

    // Simulate CUDA Latency based on GPU mode & point count
    const baseGpuMs = (state.rawPoints.length / 1000000) * 2.8; // ~2.8ms per 1M points
    const modeMultiplier = state.cudaMode === 'cub' ? 0.6 : (state.cudaMode === 'warp' ? 0.75 : 1.0);
    state.latencyMs = Math.max(0.12, baseGpuMs * modeMultiplier);
    
    state.compressionRatio = ((1 - centroids.length / state.rawPoints.length) * 100).toFixed(1);
    state.throughputMpts = ((state.rawPoints.length / 1e6) / (state.latencyMs / 1000)).toFixed(1);
    state.speedup = ((t1 - t0) / state.latencyMs).toFixed(1);

    updateHUDMetrics();
    renderPointClouds();
  }

  // ---------------------------------------------------------------------------
  // Color Mapping Helper
  // ---------------------------------------------------------------------------
  function getPointColor(p, index) {
    const color = new THREE.Color();
    if (state.colorMap === 'height') {
      const normY = Math.min(1.0, Math.max(0.0, p.y / 8.0));
      color.setHSL(0.6 - normY * 0.5, 1.0, 0.5); // Blue (low) -> Red (high)
    } else if (state.colorMap === 'distance') {
      const dist = Math.sqrt(p.x * p.x + p.z * p.z);
      const normD = Math.min(1.0, dist / 50.0);
      color.setHSL(normD * 0.7, 1.0, 0.5);
    } else if (state.colorMap === 'intensity') {
      color.setRGB(p.intensity, p.intensity * 0.8, p.intensity * 0.4);
    } else if (state.colorMap === 'cuda_blocks') {
      const blockId = Math.floor(index / 256) % 6;
      const palette = [0x00f2fe, 0x4facfe, 0x7f00ff, 0x00e676, 0xff9100, 0xff007f];
      color.setHex(palette[blockId]);
    }
    return color;
  }

  // ---------------------------------------------------------------------------
  // Render 3D Point Clouds & Wireframes
  // ---------------------------------------------------------------------------
  function renderPointClouds() {
    // 1. Remove old meshes
    if (rawPointCloudMesh) scene.remove(rawPointCloudMesh);
    if (voxelPointCloudMesh) scene.remove(voxelPointCloudMesh);
    
    while(voxelGridWireframeGroup.children.length > 0) {
      voxelGridWireframeGroup.remove(voxelGridWireframeGroup.children[0]);
    }
    while(solidVoxelGroup.children.length > 0) {
      solidVoxelGroup.remove(solidVoxelGroup.children[0]);
    }

    // 2. Render Raw Points
    if (state.viewMode === 'combined' || state.viewMode === 'raw') {
      const geo = new THREE.BufferGeometry();
      const pos = new Float32Array(state.rawPoints.length * 3);
      const cols = new Float32Array(state.rawPoints.length * 3);

      for (let i = 0; i < state.rawPoints.length; i++) {
        const p = state.rawPoints[i];
        pos[i * 3] = p.x;
        pos[i * 3 + 1] = p.y;
        pos[i * 3 + 2] = p.z;

        const c = getPointColor(p, i);
        cols[i * 3] = c.r;
        cols[i * 3 + 1] = c.g;
        cols[i * 3 + 2] = c.b;
      }

      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));

      const mat = new THREE.PointsMaterial({
        size: 0.08,
        vertexColors: true,
        transparent: true,
        opacity: state.viewMode === 'combined' ? 0.35 : 0.85
      });

      rawPointCloudMesh = new THREE.Points(geo, mat);
      scene.add(rawPointCloudMesh);
    }

    // 3. Render Downsampled Voxel Centroids
    if (state.viewMode === 'combined' || state.viewMode === 'voxel') {
      const geo = new THREE.BufferGeometry();
      const pos = new Float32Array(state.voxelCentroids.length * 3);
      const cols = new Float32Array(state.voxelCentroids.length * 3);

      for (let i = 0; i < state.voxelCentroids.length; i++) {
        const c = state.voxelCentroids[i];
        pos[i * 3] = c.x;
        pos[i * 3 + 1] = c.y;
        pos[i * 3 + 2] = c.z;

        const col = getPointColor(c, i);
        cols[i * 3] = col.r;
        cols[i * 3 + 1] = col.g;
        cols[i * 3 + 2] = col.b;
      }

      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));

      const mat = new THREE.PointsMaterial({
        size: 0.22,
        vertexColors: true,
        transparent: false
      });

      voxelPointCloudMesh = new THREE.Points(geo, mat);
      scene.add(voxelPointCloudMesh);
    }

    // 4. Render Voxel Grid Wireframe Box overlays
    if (state.showGrid) {
      const boxGeo = new THREE.BoxGeometry(state.voxelSize, state.voxelSize, state.voxelSize);
      const boxMat = new THREE.LineBasicMaterial({ color: 0x00f2fe, transparent: true, opacity: 0.15 });

      // Cap rendered wireframe boxes to prevent WebGL overhead for high counts
      let count = 0;
      state.voxelGridCells.forEach((cell) => {
        if (count < 600) {
          const wireframe = new THREE.LineSegments(new THREE.EdgesGeometry(boxGeo), boxMat);
          wireframe.position.set(
            (cell.gx + 0.5) * state.voxelSize,
            (cell.gy + 0.5) * state.voxelSize,
            (cell.gz + 0.5) * state.voxelSize
          );
          voxelGridWireframeGroup.add(wireframe);
          count++;
        }
      });
    }
  }

  // ---------------------------------------------------------------------------
  // Update HUD Metrics
  // ---------------------------------------------------------------------------
  function updateHUDMetrics() {
    document.getElementById('val-raw-points').textContent = state.rawPoints.length.toLocaleString();
    document.getElementById('val-voxel-points').textContent = state.voxelCentroids.length.toLocaleString();
    document.getElementById('val-compression').textContent = `-${state.compressionRatio} %`;
    document.getElementById('val-latency').textContent = `${state.latencyMs.toFixed(2)} ms`;
    document.getElementById('val-throughput').textContent = `${state.throughputMpts} Mpts/s`;
    document.getElementById('val-speedup').textContent = `${state.speedup}x`;
  }

  // ---------------------------------------------------------------------------
  // CUDA Thread Execution Animator
  // ---------------------------------------------------------------------------
  function populateThreadVisualizer() {
    const container = document.getElementById('thread-visualizer-grid');
    container.innerHTML = '';

    for (let t = 0; t < 8; t++) {
      const card = document.createElement('div');
      card.className = `thread-card ${t === 0 ? 'active' : ''}`;
      
      const pIdx = Math.floor(Math.random() * state.rawPoints.length);
      const pt = state.rawPoints[pIdx] || { x: 1.25, y: 0.40, z: 12.30 };
      const gx = Math.floor(pt.x / state.voxelSize);
      const gy = Math.floor(pt.y / state.voxelSize);
      const gz = Math.floor(pt.z / state.voxelSize);
      const hash = Math.abs(gx + gy * 50 + gz * 2500);

      card.innerHTML = `
        <div class="t-header">Thread T_${t} (Point #${pIdx})</div>
        <div>Coord: (${pt.x.toFixed(2)}, ${pt.y.toFixed(2)}, ${pt.z.toFixed(2)})</div>
        <div>Voxel Grid: (${gx}, ${gy}, ${gz})</div>
        <div class="t-op">atomicAdd(&Voxel[${hash}], +1)</div>
      `;
      container.appendChild(card);
    }
  }

  // Step Animation
  document.getElementById('btn-step-anim').addEventListener('click', () => {
    populateThreadVisualizer();
  });

  // ---------------------------------------------------------------------------
  // Event Listeners & UI Binding
  // ---------------------------------------------------------------------------
  document.getElementById('slider-points').addEventListener('input', (e) => {
    state.numPoints = parseInt(e.target.value);
    document.getElementById('disp-points').textContent = `${state.numPoints.toLocaleString()} pts`;
    generateLiDARPoints();
    performVoxelDownsampling();
  });

  document.getElementById('slider-voxel-size').addEventListener('input', (e) => {
    state.voxelSize = parseFloat(e.target.value);
    document.getElementById('disp-voxel-size').textContent = `${state.voxelSize.toFixed(2)} m`;
    performVoxelDownsampling();
  });

  document.getElementById('slider-noise').addEventListener('input', (e) => {
    state.noiseLevel = parseFloat(e.target.value);
    document.getElementById('disp-noise').textContent = `${state.noiseLevel.toFixed(2)} m`;
    generateLiDARPoints();
    performVoxelDownsampling();
  });

  // Presets
  document.querySelectorAll('.preset-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.preset = btn.dataset.preset;
      generateLiDARPoints();
      performVoxelDownsampling();
    });
  });

  // View Mode Toggles
  document.querySelectorAll('#view-mode-toggles .toggle-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#view-mode-toggles .toggle-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.viewMode = btn.dataset.mode;
      renderPointClouds();
    });
  });

  document.getElementById('chk-show-grid').addEventListener('change', (e) => {
    state.showGrid = e.target.checked;
    renderPointClouds();
  });

  document.getElementById('select-colormap').addEventListener('change', (e) => {
    state.colorMap = e.target.value;
    renderPointClouds();
  });

  document.getElementById('select-cuda-mode').addEventListener('change', (e) => {
    state.cudaMode = e.target.value;
    performVoxelDownsampling();
  });

  // Reset Camera
  document.getElementById('btn-reset-view').addEventListener('click', () => {
    camera.position.set(0, 12, -22);
    controls.target.set(0, 2, 15);
    controls.update();
  });

  // Modal Handlers
  const codeModal = document.getElementById('modal-code');
  document.getElementById('btn-cuda-code').addEventListener('click', () => codeModal.classList.add('open'));
  document.getElementById('btn-close-code').addEventListener('click', () => codeModal.classList.remove('open'));
  document.getElementById('btn-case-study').addEventListener('click', () => {
    window.open('../case_study.md', '_blank');
  });

  // Responsive Resizing
  window.addEventListener('resize', () => {
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, container.clientHeight);
  });

  // ---------------------------------------------------------------------------
  // Initialize Engine & Render Loop
  // ---------------------------------------------------------------------------
  generateLiDARPoints();
  performVoxelDownsampling();
  populateThreadVisualizer();

  function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  }
  animate();
});
