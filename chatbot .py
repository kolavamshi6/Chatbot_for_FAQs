import re
import logging
import webbrowser
from threading import Timer

from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from spellchecker import SpellChecker


nltk.download("stopwords")
nltk.download("wordnet")

app = Flask(__name__)

logging.basicConfig(level=logging.INFO)

stop_words = set(stopwords.words("english"))

lemmatizer = WordNetLemmatizer()

spell = SpellChecker()

faqs = [
{
"question":"What is your return policy?",
"answer":"You can return any item within 10 days of purchase for a full refund."
},

{
"question":"How do I track my order?",
"answer":"You can track your order using the tracking link sent to your email after shipping."
},

{
"question":"Do you offer international shipping?",
"answer":"Yes, we ship to most countries worldwide. Shipping fees may apply."
},

{
"question":"How can I contact customer support?",
"answer":"You can contact customer support through email at support@example.com."
},

{
"question":"What are your shipping options?",
"answer":"We offer standard shipping 4 to 5 days, express shipping and overnight shipping."
},

{
"question":"What payment methods do you accept?",
"answer":"We accept credit cards, debit cards, PayPal and bank transfers."
},

{
"question":"How do I change my password?",
"answer":"Go to your account settings and click Change Password."
},

{
"question":"Is my personal information secure?",
"answer":"Yes, your information is protected using encryption."
},

{
"question":"What services does BekiTech offer?",
"answer":"BekiTech provides web development, mobile app development, UI UX design, cloud services and software solutions."
},

{
"question":"Which technologies do you use?",
"answer":"We use React, Angular, Vue.js, Node.js, Django, Flask, .NET, Flutter, AWS and Azure."
},

{
"question":"Do you develop mobile apps?",
"answer":"Yes, we build Android and iOS mobile applications."
},

{
"question":"Do you offer web development?",
"answer":"Yes, we create modern responsive websites."
},

{
"question":"Do you provide UI UX design?",
"answer":"Yes, we design attractive and user friendly interfaces."
},

{
"question":"Do you provide cloud solutions?",
"answer":"Yes, we provide cloud migration and deployment services."
},

{
"question":"Do you provide ecommerce development?",
"answer":"Yes, we build ecommerce websites with payment integration."
},

{
"question":"Do you offer support and maintenance?",
"answer":"Yes, we provide application support and updates."
},

{
"question":"What is your project process?",
"answer":"Our process includes requirement analysis, design, development, testing and deployment."
},

{
"question":"Do you sign NDAs?",
"answer":"Yes, we sign NDAs and protect client confidentiality."
},

{
"question":"How can I contact you?",
"answer":"You can contact us through email or phone for project discussion."
},

{
"question":"What is your pricing?",
"answer":"Pricing depends on project requirements. Contact us for a free quotation."
},

{
"question":"How do I get started?",
"answer":"Contact us for a free consultation and project discussion."
}

]


def correct_spelling(text):
    words=text.split()
    fixed=[]
    for word in words:
        correction=spell.correction(word)
        if correction:
            fixed.append(correction)
        else:
            fixed.append(word)
    return " ".join(fixed)

def preprocess(text):
    text=correct_spelling(text)
    text=text.lower()
    words=text.split()
    words=[
        lemmatizer.lemmatize(word)
        for word in words
        if word.isalnum()
        and word not in stop_words
    ]
    return " ".join(words)

print("Loading AI model...")

model = SentenceTransformer(
"sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

questions=[
preprocess(faq["question"])
for faq in faqs
]


answers=[
faq["answer"]
for faq in faqs
]

question_embeddings=model.encode(
questions,
convert_to_numpy=True
)


def highlight(answer,question):
    words=set(preprocess(question).split())
    result=[]
    for w in answer.split():
        clean=re.sub(
            r"[^\w]",
            "",
            w.lower()
        )
        if clean in words:
            result.append(
                f"<mark>{w}</mark>"
            )
        else:
            result.append(w)
    return " ".join(result)

@app.route("/")

def home():
    return """
<!DOCTYPE html>
<html>
<head>
<title>Chatbot</title>
<style>

body{
font-family:Arial;
background:#667eea;
display:flex;
justify-content:center;
align-items:center;
height:100vh;
}

.chat{
width:500px;
background:white;
border-radius:15px;
overflow:hidden;
}


.header{
background:#ff6600;
color:white;
padding:20px;
text-align:center;
}


#messages{
height:450px;
overflow:auto;
padding:15px;
}


.user{
background:#ff6600;
color:white;
padding:10px;
margin:10px;
border-radius:10px;
}


.bot{
background:#eee;
padding:10px;
margin:10px;
border-radius:10px;
}


input{
width:80%;
padding:10px;
}


button{
padding:10px;
background:#ff6600;
color:white;
border:none;
}


</style>
</head>

<body>
<div class="chat">
<div class="header">

🤖 Chatbot

</div>

<div id="messages">
<div class="bot">
Hello 👋 Ask me anything

</div>
</div>

<input id="msg"
placeholder="Ask question">

<button onclick="send()">

Send

</button>
</div>

<script>
async function send(){
let box=document.getElementById("msg");
let text=box.value;
if(text=="")return;
add(text,"user");
let res=await fetch("/chat",{
method:"POST",
headers:{
"Content-Type":"application/json"
},
body:JSON.stringify({
message:text
})
});

let data=await res.json();

add(
data.answer+
"<br>Confidence: "+
data.confidence.toFixed(2),
"bot"
);

box.value="";
}

function add(text,type){
let div=document.createElement("div");
div.className=type;
div.innerHTML=text;
document.getElementById("messages")
.appendChild(div);
}

</script>
</body>
</html>
"""


@app.route("/chat",methods=["POST"])

def chat():

    user=request.json["message"]

    processed=preprocess(user)

    emb=model.encode(

        [processed],

        convert_to_numpy=True
    )
    score=cosine_similarity(

        emb,

        question_embeddings

    )[0]

    index=np.argmax(score)

    confidence=score[index]

    if confidence >=0.55:

        answer=answers[index]

        answer=highlight(answer,user)

    else:

        answer="Sorry, I don't have this information."

    return jsonify({

        "answer":answer,
        "confidence":float(confidence)

    })





def open_browser():

    webbrowser.open(
        "http://127.0.0.1:5000"
    )


if __name__=="__main__":

    Timer(
        2,
        open_browser
    ).start()

    print("🤖 Chatbot running")

    app.run(
        debug=True
    )