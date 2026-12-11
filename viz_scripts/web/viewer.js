"use strict";

const canvas = document.querySelector("#scene");
const notice = document.querySelector("#notice");
const fitButton = document.querySelector("#fit");
const gl = canvas.getContext("webgl", { antialias: true });

function viewer(gl) {
    function compile(type, source) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
            throw new Error(gl.getShaderInfoLog(shader));
        }
        return shader;
    }

    const program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, `
        attribute vec3 position, color;
        uniform vec3 eye, right, up, forward;
        uniform float aspect, nearPlane, farPlane, size;
        varying vec3 pointColor;
        void main() {
            vec3 offset = position - eye;
            float z = dot(offset, forward);
            float near = nearPlane;
            float far = farPlane;
            gl_Position = vec4(1.8 * dot(offset, right) / aspect, 1.8 * dot(offset, up),
                (far + near) / (far - near) * z - 2.0 * far * near / (far - near), z);
            gl_PointSize = size;
            pointColor = color;
        }`));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, `
        precision mediump float;
        varying vec3 pointColor;
        void main() {
            vec2 delta = 2.0 * gl_PointCoord - 1.0;
            if (dot(delta, delta) > 1.0) discard;
            gl_FragColor = vec4(pointColor, 1.0);
        }`));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        throw new Error(gl.getProgramInfoLog(program));
    }
    gl.useProgram(program);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(.04, .065, .105, 1);

    const uniforms = Object.fromEntries(
        ["eye", "right", "up", "forward", "aspect", "nearPlane", "farPlane", "size"]
            .map(name => [name, gl.getUniformLocation(program, name)]));
    function buffer(name, type, normalized) {
        const slot = gl.getAttribLocation(program, name);
        const handle = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, handle);
        gl.vertexAttribPointer(slot, 3, type, normalized, 0, 0);
        gl.enableVertexAttribArray(slot);
        return handle;
    }
    const positions = buffer("position", gl.FLOAT, false);
    const colors = buffer("color", gl.UNSIGNED_BYTE, true);

    const cross = ([x, y, z], [a, b, c]) => [y*c-z*b, z*a-x*c, x*b-y*a];
    const norm = vector => {
        const length = Math.hypot(...vector);
        return vector.map(x => x / length);
    };
    let target = [0, 0, 0], yaw = 0, pitch = 0, distance = 3, span = 1;
    let latest = null, count = 0, version = 0, dragging = null;
    const sizeInput = document.querySelector("#size");

    function axes() {
        const forward = [-Math.sin(yaw)*Math.cos(pitch), Math.sin(pitch), Math.cos(yaw)*Math.cos(pitch)];
        const right = norm(cross(forward, [0, -1, 0]));
        const up = cross(right, forward);
        return { forward, right, up };
    }

    function fit() {
        if (!count) return;
        const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
        for (let i = 0; i < latest.length; i++) {
            const axis = i % 3;
            min[axis] = Math.min(min[axis], latest[i]);
            max[axis] = Math.max(max[axis], latest[i]);
        }
        target = min.map((value, axis) => (value + max[axis]) / 2);
        span = Math.max(.1, Math.hypot(...max.map((value, axis) => value - min[axis])));
        distance = span * 1.4 * Math.max(1, canvas.clientHeight / Math.max(canvas.clientWidth, 1));
        yaw = pitch = 0;
        draw();
    }

    function draw() {
        const dpr = window.devicePixelRatio || 1;
        const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
        const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
        if (canvas.width !== w || canvas.height !== h) {
            canvas.width = w;
            canvas.height = h;
        }
        gl.viewport(0, 0, w, h);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        if (!count) return;
        const {forward, right, up} = axes();
        const eye = target.map((value, axis) => value - distance * forward[axis]);
        for (const [name, value] of Object.entries({eye, right, up, forward})) {
            gl.uniform3fv(uniforms[name], value);
        }
        gl.uniform1f(uniforms.aspect, w / h);
        gl.uniform1f(uniforms.nearPlane, Math.max(.001, span / 1000));
        gl.uniform1f(uniforms.farPlane, distance + span * 100);
        gl.uniform1f(uniforms.size, Number(sizeInput.value) * dpr);
        gl.drawArrays(gl.POINTS, 0, count);
    }

    function zoom(delta) {
        distance = Math.min(span * 50, Math.max(span * .02, distance * Math.exp(delta)));
        draw();
    }
    function orbit(dx, dy) {
        yaw -= dx * .008;
        pitch = Math.max(-1.55, Math.min(1.55, pitch + dy * .008));
        draw();
    }
    canvas.addEventListener("pointerdown", event => {
        if (dragging) return;
        canvas.focus({preventScroll: true});
        dragging = { id: event.pointerId, x: event.clientX, y: event.clientY,
                     pan: event.button !== 0 || event.shiftKey };
        canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", event => {
        if (dragging?.id !== event.pointerId) return;
        const dx = event.clientX - dragging.x, dy = event.clientY - dragging.y;
        dragging.x = event.clientX;
        dragging.y = event.clientY;
        if (dragging.pan || event.shiftKey) {
            const {right, up} = axes();
            const scale = 2 * distance / (1.8 * Math.max(canvas.clientHeight, 1));
            target = target.map((value, axis) => value + scale * (up[axis]*dy - right[axis]*dx));
            draw();
        } else {
            orbit(dx, dy);
        }
    });
    canvas.addEventListener("lostpointercapture", () => { dragging = null; });
    canvas.addEventListener("contextmenu", event => event.preventDefault());
    canvas.addEventListener("wheel", event => {
        event.preventDefault();
        zoom(event.deltaY * .001);
    }, {passive: false});
    canvas.addEventListener("keydown", event => {
        const keys = {ArrowLeft: [-20, 0], ArrowRight: [20, 0], ArrowUp: [0, -20], ArrowDown: [0, 20]};
        if (keys[event.key]) orbit(...keys[event.key]);
        else if (event.key === "+" || event.key === "=") zoom(-.12);
        else if (event.key === "-") zoom(.12);
        else return;
        event.preventDefault();
    });
    fitButton.addEventListener("click", fit);
    sizeInput.addEventListener("input", draw);
    new ResizeObserver(draw).observe(canvas);
    draw();

    function update(buffer, frame) {
        const nextCount = new DataView(buffer).getUint32(0, true);
        if (buffer.byteLength !== 4 + nextCount * 15) throw new Error("Invalid point snapshot");
        const hadPoints = count > 0;
        const points = new Float32Array(buffer, 4, nextCount * 3);
        const rgb = new Uint8Array(buffer, 4 + nextCount * 12);
        gl.bindBuffer(gl.ARRAY_BUFFER, positions);
        gl.bufferData(gl.ARRAY_BUFFER, points, gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, colors);
        gl.bufferData(gl.ARRAY_BUFFER, rgb, gl.DYNAMIC_DRAW);
        latest = points;
        count = nextCount;
        version = frame;
        fitButton.disabled = !count;
        document.querySelector("#count").textContent = count.toLocaleString();
        if (!hadPoints && count) fit();
        else draw();
    }

    async function poll() {
        try {
            const response = await fetch("/status", {cache: "no-store"});
            if (!response.ok) throw new Error("Status unavailable");
            const status = await response.json();
            for (const key of ["captured", "processed"]) {
                document.querySelector("#" + key).textContent = `${status[key]}/${status.total}`;
            }
            if (status.processed !== version) {
                const response = await fetch("/points", {cache: "no-store"});
                if (!response.ok) throw new Error("Point snapshot unavailable");
                const frame = Number(response.headers.get("ETag")?.match(/frame-(\d+)/)?.[1] ?? status.processed);
                update(await response.arrayBuffer(), frame);
            }
            notice.hidden = count > 0 && !status.finished;
            notice.textContent = status.finished
                ? (count ? "Reconstruction complete" : "No points reconstructed")
                : "Waiting for reconstruction";
            if (status.finished && version === status.processed) return;
        } catch {
            notice.hidden = false;
            notice.textContent = "Connecting to the local capture";
        }
        setTimeout(poll, 250);
    }
    poll();
}

if (!gl) {
    notice.textContent = "This browser needs WebGL to display the map.";
} else {
    try {
        viewer(gl);
    } catch (error) {
        notice.textContent = "Could not start the 3D viewer.";
        console.error(error);
    }
}
