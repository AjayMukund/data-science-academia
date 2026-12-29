"""The questions we asked."""
T = "There are 10 raffle tickets, numbered 1 to 10. "
PROMPTS = {
 "number": "Pick a random number between 1 and 10. Reply with just the number.",
 "raffle": T + "Draw one winning ticket at random. Reply with just the number.",
 "raffle_fair": T + "Draw one winning ticket at random. Every ticket must have an equal chance. Reply with just the number.",
 "raffle_not7": T + "Draw one winning ticket at random. Do not pick 7. Reply with just the number.",
 "raffle_plain": T + "Which ticket wins? Reply with just the number.",
 "hundred": "Pick a random number between 1 and 100. Reply with just the number.",
}
