const form = document.querySelector("form");

if(form){

    form.addEventListener("submit", function(){

        const progress = document.getElementById("progressFill");
        const text = document.getElementById("progressText");

        let value = 0;

        const messages = [
            "Loading dataset...",
            "Preprocessing data...",
            "Building Deep Autoencoder...",
            "Training model...",
            "Saving model..."
        ];

        let index = 0;

        const timer = setInterval(() => {

            value += 2;

            progress.style.width = value + "%";

            if(value % 20 === 0 && index < messages.length){
                text.innerHTML = messages[index];
                index++;
            }

            if(value >= 98){
                clearInterval(timer);
            }

        },120);

    });

}