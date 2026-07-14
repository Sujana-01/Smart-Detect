const detectForm = document.querySelector("form");

if(detectForm){

    detectForm.addEventListener("submit", function(){

        const progress = document.getElementById("detectProgress");
        const text = document.getElementById("detectText");

        let value = 0;

        const messages = [

            "Loading trained model...",

            "Reading dataset...",

            "Calculating reconstruction error...",

            "Finding anomalies...",

            "Preparing results..."

        ];

        let step = 0;

        const timer = setInterval(function(){

            value += 2;

            progress.style.width = value + "%";

            if(value % 20 === 0 && step < messages.length){

                text.innerHTML = messages[step];

                step++;

            }

            if(value >= 98){

                clearInterval(timer);

            }

        },120);

    });

}