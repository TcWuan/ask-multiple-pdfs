css = '''
<style>
body {
    font-family: sans-serif;
    background-color: #fff; /* Màu nền trắng */
    color: #000; /* Màu chữ đen */
}

.chat-container {
    width: 80%;
    max-width: 1000px;
    margin: 20px auto;
    border-radius: 10px;
    overflow: hidden;
    box-shadow: 0 0 10px rgba(0, 0, 0, 0.1);
}

.chat-area {
    padding: 20px;
    background-color: #fff; /* Màu nền trắng */
}

.chat-message {
    display: flex;
    margin-bottom: 15px;
    align-items: flex-start;
}

.chat-message.user {
    justify-content: flex-end;
}

.chat-message.bot {
    justify-content: flex-start;
}

.chat-message .avatar {
    width: 40px;
    height: 40px;
    border-radius: 50%;
    overflow: hidden;
    margin-right: 15px;
}

.chat-message.user .avatar {
    margin-left: 15px;
    margin-right: 0;
}

.chat-message .avatar img {
    width: 100%;
    height: 100%;
    object-fit: cover;
}

.chat-message .message {
    background-color: #f0f0f0;
    padding: 10px 15px;
    border-radius: 20px;
    word-wrap: break-word;
    max-width: 85%;
    font-size: 16px;
    line-height: 1.4;
    color: #000; /* Màu chữ đen */
}

.chat-message.user .message {
    background-color: #e2e2e2;
    color: #000; /* Màu chữ đen */
}

.interaction-buttons {
    display: flex;
    justify-content: flex-start;
    margin-top: 5px;
}

.interaction-buttons button {
    background-color: transparent;
    border: none;
    cursor: pointer;
    margin-right: 10px;
    font-size: 20px;
    color: #777;
    transition: color 0.2s;
}

.interaction-buttons button:hover {
    color: #333;
}

.input-area {
    padding: 15px;
    background-color: #fff; /* Màu nền trắng */
    border-top: 1px solid #ddd;
    text-align: center;
}

.input-area input[type="text"] {
    width: 70%;
    padding: 10px;
    border: 1px solid #ccc;
    border-radius: 25px;
    font-size: 16px;
    outline: none;
    color: #000; /* Màu chữ đen */
}

.input-area button {
    padding: 10px 20px;
    background-color: #007bff;
    color: white;
    border: none;
    border-radius: 25px;
    cursor: pointer;
    font-size: 16px;
    margin-left: 10px;
    transition: background-color 0.2s;
}

.input-area button:hover {
    background-color: #0056b3;
}
</style>
'''

bot_template = '''
<div class="chat-message bot">
    <div class="avatar">
        <img src="https://i.ibb.co/cN0nmSj/Screenshot-2023-05-28-at-02-37-21.png" style="max-height: 78px; max-width: 78px; border-radius: 50%; object-fit: cover;">
    </div>
    <div class="message">
        {{MSG}}
    </div>
</div>
'''

user_template = '''
<div class="chat-message user">
    <div class="message">
        {{MSG}}
    </div>
    <div class="avatar">
        <img src="https://dsp.vn/images/logo.png" style="max-height: 78px; max-width: 78px; border-radius: 50%; object-fit: cover;">
    </div>
</div>
'''