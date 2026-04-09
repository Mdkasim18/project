let currentResults = [];

window.onload = async function() {
    const response = await fetch("/featured");
    currentResults = await response.json();
    displayResults(currentResults);
};

function showLoader() {
    document.getElementById("loader").classList.remove("hidden");
}

function hideLoader() {
    document.getElementById("loader").classList.add("hidden");
}

async function searchText() {
    const query = document.getElementById("searchInput").value;

    showLoader();

    const response = await fetch("/text-search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: query, limit: 20 })
    });

    currentResults = await response.json();
    hideLoader();
    displayResults(currentResults);
}

async function searchImage() {
    const fileInput = document.getElementById("imageUpload");

    if (!fileInput.files[0]) {
        alert("Please select an image.");
        return;
    }

    const formData = new FormData();
    formData.append("image", fileInput.files[0]);

    showLoader();

    const response = await fetch("/image-search", {
        method: "POST",
        body: formData
    });

    currentResults = await response.json();
    hideLoader();
    displayResults(currentResults);
}

function displayResults(results) {
    const container = document.getElementById("results");
    container.innerHTML = "";

    results.forEach(item => {
        const card = document.createElement("div");
        card.className = "product-card";

        card.innerHTML = `
            <img src="/data/images/${item.id}.jpg">

            <div class="product-info">
                <div class="product-name">${item.name}</div>
                <div>${item.category} | ${item.color}</div>
                <div class="price">₹${item.price}</div>

                <div class="card-actions">
                    <button onclick="viewProduct('${item.id}')">View</button>
                    <button onclick="addToCart('${item.id}')">Add</button>
                </div>
            </div>
        `;

        container.appendChild(card);
    });
}

function addToCart(id) {
    alert("Added to cart: " + id);
}

function viewProduct(id) {
    alert("Open product page: " + id);
}

function startVoice() {
    const recognition = new webkitSpeechRecognition();
    const lang = document.getElementById("languageSelect").value;

    recognition.lang = lang;

    recognition.onresult = function(event) {
        document.getElementById("searchInput").value =
            event.results[0][0].transcript;
        searchText();
    };

    recognition.start();
}

async function generateAI() {

    const age = document.getElementById("aiAge").value;
    const gender = document.getElementById("aiGender").value;
    const size = document.getElementById("aiSize").value;
    const occasion = document.getElementById("aiOccasion").value;

    const response = await fetch("/contextual-ai", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            age: age,
            gender: gender,
            size: size,
            occasion: occasion
        })
    });

    const data = await response.json();
    displayResults(data);
}