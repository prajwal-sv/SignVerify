// app.js - makes the page work (preview, verify, animations, reset)

// the same threshold as outputs/threshold.json
const THRESHOLD = 0.59;

// ===== 1. Find the elements on the page (by their id) =====
const file1 = document.getElementById("file1");
const file2 = document.getElementById("file2");
const preview1 = document.getElementById("preview1");
const preview2 = document.getElementById("preview2");
const hint1 = document.getElementById("hint1");
const hint2 = document.getElementById("hint2");
const verifyBtn = document.getElementById("verifyBtn");
const resetBtn = document.getElementById("resetBtn");
const errorText = document.getElementById("error");
const resultBox = document.getElementById("result");
const scoreText = document.getElementById("score");
const distanceText = document.getElementById("distance");
const badge = document.getElementById("badge");
const needle = document.getElementById("needle");


// ===== 2. Show a preview when an image is chosen =====
function showPreview(input, preview, hint) {
    const file = input.files[0];
    errorText.textContent = "";

    // nothing chosen
    if (!file) {
        preview.classList.remove("show");
        hint.style.display = "";
        return;
    }

    // only PNG and JPG are allowed
    if (file.type !== "image/png" && file.type !== "image/jpeg") {
        errorText.textContent = "Wrong file type. Choose a PNG or JPG image.";
        input.value = "";                 // clear the wrong file
        preview.classList.remove("show");
        hint.style.display = "";
        return;
    }

    // show the picture and hide the "Click to choose" text
    preview.src = URL.createObjectURL(file);
    preview.classList.add("show");
    hint.style.display = "none";
}

file1.addEventListener("change", function () { showPreview(file1, preview1, hint1); });
file2.addEventListener("change", function () { showPreview(file2, preview2, hint2); });


// ===== 3. Count a number up slowly (for the score animation) =====
function countUp(element, target) {
    let current = 0;
    const step = target / 40;             // reach the target in 40 small steps

    const timer = setInterval(function () {
        current = current + step;
        if (current >= target) {
            current = target;
            clearInterval(timer);         // stop counting
        }
        element.textContent = current.toFixed(1);
    }, 25);                               // one step every 25 milliseconds
}


// ===== 4. Send both images to the backend =====
async function verifySignatures() {
    errorText.textContent = "";
    resultBox.classList.remove("show");

    // check both images are chosen
    if (!file1.files[0] || !file2.files[0]) {
        errorText.textContent = "Choose both signature images first.";
        return;
    }

    // put both images in a form (names must match the backend)
    const formData = new FormData();
    formData.append("reference", file1.files[0]);
    formData.append("comparison", file2.files[0]);

    // disable the button while waiting
    verifyBtn.disabled = true;
    verifyBtn.textContent = "Checking...";

    try {
        const response = await fetch("/verify", { method: "POST", body: formData });
        const data = await response.json();

        // the backend sent an error message
        if (!response.ok || data.error) {
            errorText.textContent = data.error || "The server could not check these images. Try other images.";
            return;
        }

        // badge: green or red
        if (data.prediction === "same_writer") {
            badge.textContent = "Same writer";
            badge.className = "badge same";
        } else {
            badge.textContent = "Different writer";
            badge.className = "badge different";
        }

        distanceText.textContent = data.distance;

        // show the result box, with the needle at the start
        needle.style.left = "0%";
        resultBox.classList.add("show");
        resultBox.scrollIntoView({ behavior: "smooth", block: "center" });

        // start the animations: score counts up, needle slides to the distance
        countUp(scoreText, data.similarity);
        setTimeout(function () {
            const position = Math.min(data.distance / 2, 1) * 100;   // distance 0..2 -> 0..100%
            needle.style.left = position + "%";
        }, 100);

    } catch (err) {
        // fetch failed = server is not running
        errorText.textContent = "Can't reach the server. Start the backend, then click Verify again.";

    } finally {
        verifyBtn.disabled = false;
        verifyBtn.textContent = "Verify";
    }
}

verifyBtn.addEventListener("click", verifySignatures);


// ===== 5. Reset everything =====
function resetPage() {
    file1.value = "";
    file2.value = "";
    preview1.classList.remove("show");
    preview2.classList.remove("show");
    hint1.style.display = "";
    hint2.style.display = "";
    resultBox.classList.remove("show");
    errorText.textContent = "";
}

resetBtn.addEventListener("click", resetPage);


// ===== 6. Slide sections in when you scroll to them =====
const sections = document.querySelectorAll(".section");

// this "observer" tells us when a section comes on the screen
const observer = new IntersectionObserver(function (entries) {
    entries.forEach(function (entry) {
        if (entry.isIntersecting) {
            entry.target.classList.add("visible");
            observer.unobserve(entry.target);     // animate only once
        }
    });
}, { threshold: 0.15 });

sections.forEach(function (section) {
    section.classList.add("reveal");
    observer.observe(section);
});