window.bluefoldRecording = {
  "model": "Qwen2.5 1.5B Instruct",
  "sha256": "183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4",
  "runtime": "llama-cpp-python 0.3.16",
  "system": "Solve the word problem. Write a short calculation, then end with 'Answer: ' and the integer answer alone. Keep your work under 80 words.",
  "example": [
    {
      "role": "user",
      "content": "A van carries 7 boxes of 8 cups. If 2 cups break, how many are intact?"
    },
    {
      "role": "assistant",
      "content": "7 × 8 = 56 cups. Removing the broken cups leaves 56 − 2 = 54.\nAnswer: 54"
    }
  ],
  "settings": {
    "max_tokens": 256,
    "top_p": 0.95,
    "top_k": 40,
    "repeat_penalty": 1.0
  },
  "greedyTemperature": 0,
  "sampleTemperature": 0.7,
  "seedRule": "1000 + 10 * zero-based question index + draw (0 for greedy, 1 through 7 for samples)",
  "cases": [
    {
      "id": "Q01",
      "question": "A printer makes 18 labels per minute. It runs for 7 minutes, then 23 labels are discarded. How many usable labels remain?",
      "expected": 103,
      "greedy": {
        "answer": null,
        "input": 140,
        "output": 27
      },
      "samples": [
        {
          "answer": 103,
          "input": 140,
          "output": 34
        },
        {
          "answer": 103,
          "input": 140,
          "output": 34
        },
        {
          "answer": null,
          "input": 140,
          "output": 31
        },
        {
          "answer": 103,
          "input": 140,
          "output": 33
        },
        {
          "answer": null,
          "input": 140,
          "output": 30
        },
        {
          "answer": 103,
          "input": 140,
          "output": 34
        },
        {
          "answer": 103,
          "input": 140,
          "output": 44
        }
      ]
    },
    {
      "id": "Q02",
      "question": "A theater has 12 rows of 15 seats. Three rows are empty. Across the remaining nine rows, exactly 7 seats are empty in total. How many people are seated?",
      "expected": 128,
      "greedy": {
        "answer": 72,
        "input": 148,
        "output": 77
      },
      "samples": [
        {
          "answer": 128,
          "input": 148,
          "output": 77
        },
        {
          "answer": 128,
          "input": 148,
          "output": 66
        },
        {
          "answer": null,
          "input": 148,
          "output": 51
        },
        {
          "answer": null,
          "input": 148,
          "output": 94
        },
        {
          "answer": 72,
          "input": 148,
          "output": 100
        },
        {
          "answer": 128,
          "input": 148,
          "output": 63
        },
        {
          "answer": 173,
          "input": 148,
          "output": 36
        }
      ]
    },
    {
      "id": "Q03",
      "question": "A notebook and a pen cost 34 dollars together. The notebook costs 18 dollars more than the pen. How many dollars does the pen cost?",
      "expected": 8,
      "greedy": {
        "answer": 8,
        "input": 141,
        "output": 93
      },
      "samples": [
        {
          "answer": null,
          "input": 141,
          "output": 161
        },
        {
          "answer": 8,
          "input": 141,
          "output": 89
        },
        {
          "answer": 8,
          "input": 141,
          "output": 77
        },
        {
          "answer": 8,
          "input": 141,
          "output": 88
        },
        {
          "answer": 9,
          "input": 141,
          "output": 68
        },
        {
          "answer": null,
          "input": 141,
          "output": 120
        },
        {
          "answer": 8,
          "input": 141,
          "output": 57
        }
      ]
    },
    {
      "id": "Q04",
      "question": "Five machines make five parts in five minutes. At the same rate, how many minutes do 25 machines need to make 100 parts?",
      "expected": 20,
      "greedy": {
        "answer": null,
        "input": 140,
        "output": 54
      },
      "samples": [
        {
          "answer": null,
          "input": 140,
          "output": 46
        },
        {
          "answer": null,
          "input": 140,
          "output": 64
        },
        {
          "answer": null,
          "input": 140,
          "output": 28
        },
        {
          "answer": 4,
          "input": 140,
          "output": 70
        },
        {
          "answer": null,
          "input": 140,
          "output": 68
        },
        {
          "answer": null,
          "input": 140,
          "output": 43
        },
        {
          "answer": 5,
          "input": 140,
          "output": 41
        }
      ]
    },
    {
      "id": "Q05",
      "question": "A bus starts with 41 riders. At each of the next three stops, 8 riders leave and 5 board. How many riders are on board after the third stop?",
      "expected": 32,
      "greedy": {
        "answer": null,
        "input": 146,
        "output": 51
      },
      "samples": [
        {
          "answer": null,
          "input": 146,
          "output": 39
        },
        {
          "answer": 15,
          "input": 146,
          "output": 30
        },
        {
          "answer": 43,
          "input": 146,
          "output": 40
        },
        {
          "answer": 15,
          "input": 146,
          "output": 24
        },
        {
          "answer": 64,
          "input": 146,
          "output": 24
        },
        {
          "answer": 32,
          "input": 146,
          "output": 46
        },
        {
          "answer": null,
          "input": 146,
          "output": 53
        }
      ]
    },
    {
      "id": "Q06",
      "question": "A tank is three fifths full. Adding 28 liters fills it to the top. How many liters did it contain before the addition?",
      "expected": 42,
      "greedy": {
        "answer": 40,
        "input": 138,
        "output": 70
      },
      "samples": [
        {
          "answer": null,
          "input": 138,
          "output": 54
        },
        {
          "answer": 112,
          "input": 138,
          "output": 64
        },
        {
          "answer": null,
          "input": 138,
          "output": 224
        },
        {
          "answer": null,
          "input": 138,
          "output": 38
        },
        {
          "answer": null,
          "input": 138,
          "output": 49
        },
        {
          "answer": null,
          "input": 138,
          "output": 110
        },
        {
          "answer": 168,
          "input": 138,
          "output": 74
        }
      ]
    },
    {
      "id": "Q07",
      "question": "A cyclist rides 12 km at 16 km per hour, rests 15 minutes, then rides 18 km at 24 km per hour. How many minutes does the trip take including the rest?",
      "expected": 105,
      "greedy": {
        "answer": 90,
        "input": 155,
        "output": 169
      },
      "samples": [
        {
          "answer": 75,
          "input": 155,
          "output": 85
        },
        {
          "answer": null,
          "input": 155,
          "output": 172
        },
        {
          "answer": null,
          "input": 155,
          "output": 45
        },
        {
          "answer": null,
          "input": 155,
          "output": 187
        },
        {
          "answer": 105,
          "input": 155,
          "output": 142
        },
        {
          "answer": 105,
          "input": 155,
          "output": 203
        },
        {
          "answer": 25,
          "input": 155,
          "output": 77
        }
      ]
    },
    {
      "id": "Q08",
      "question": "A shop takes 20 percent off a jacket and then subtracts a 6 dollar coupon. The final price is 50 dollars. What was the original price in dollars?",
      "expected": 70,
      "greedy": {
        "answer": 70,
        "input": 146,
        "output": 121
      },
      "samples": [
        {
          "answer": null,
          "input": 146,
          "output": 94
        },
        {
          "answer": 70,
          "input": 146,
          "output": 123
        },
        {
          "answer": 56,
          "input": 146,
          "output": 45
        },
        {
          "answer": 70,
          "input": 146,
          "output": 128
        },
        {
          "answer": 72,
          "input": 146,
          "output": 105
        },
        {
          "answer": null,
          "input": 146,
          "output": 115
        },
        {
          "answer": 70,
          "input": 146,
          "output": 119
        }
      ]
    },
    {
      "id": "Q09",
      "question": "There are 47 hikers. Each van seats 6 hikers. Two vans are already available. How many additional vans must the group rent?",
      "expected": 6,
      "greedy": {
        "answer": null,
        "input": 140,
        "output": 49
      },
      "samples": [
        {
          "answer": 8,
          "input": 140,
          "output": 26
        },
        {
          "answer": null,
          "input": 140,
          "output": 45
        },
        {
          "answer": null,
          "input": 140,
          "output": 41
        },
        {
          "answer": null,
          "input": 140,
          "output": 33
        },
        {
          "answer": 1,
          "input": 140,
          "output": 32
        },
        {
          "answer": null,
          "input": 140,
          "output": 44
        },
        {
          "answer": null,
          "input": 140,
          "output": 45
        }
      ]
    },
    {
      "id": "Q10",
      "question": "Mina has twice as many stickers as Jo. After Mina gives Jo 9 stickers, they have equal amounts. How many stickers did Mina have at the start?",
      "expected": 36,
      "greedy": {
        "answer": null,
        "input": 144,
        "output": 51
      },
      "samples": [
        {
          "answer": 36,
          "input": 144,
          "output": 179
        },
        {
          "answer": 9,
          "input": 144,
          "output": 61
        },
        {
          "answer": null,
          "input": 144,
          "output": 34
        },
        {
          "answer": null,
          "input": 144,
          "output": 160
        },
        {
          "answer": 36,
          "input": 144,
          "output": 73
        },
        {
          "answer": 36,
          "input": 144,
          "output": 112
        },
        {
          "answer": 36,
          "input": 144,
          "output": 90
        }
      ]
    },
    {
      "id": "Q11",
      "question": "A sequence of 8 daily readings has a mean of 19. The first 5 readings have a mean of 16. What is the mean of the last 3 readings?",
      "expected": 24,
      "greedy": {
        "answer": 24,
        "input": 148,
        "output": 88
      },
      "samples": [
        {
          "answer": 24,
          "input": 148,
          "output": 88
        },
        {
          "answer": 24,
          "input": 148,
          "output": 87
        },
        {
          "answer": 24,
          "input": 148,
          "output": 83
        },
        {
          "answer": 24,
          "input": 148,
          "output": 88
        },
        {
          "answer": 24,
          "input": 148,
          "output": 88
        },
        {
          "answer": null,
          "input": 148,
          "output": 90
        },
        {
          "answer": 24,
          "input": 148,
          "output": 92
        }
      ]
    },
    {
      "id": "Q12",
      "question": "A snail climbs 5 meters each day and slides down 2 meters each night. Starting at the bottom, on which day does it first reach the top of a 20 meter wall?",
      "expected": 6,
      "greedy": {
        "answer": 20,
        "input": 149,
        "output": 91
      },
      "samples": [
        {
          "answer": null,
          "input": 149,
          "output": 47
        },
        {
          "answer": null,
          "input": 149,
          "output": 53
        },
        {
          "answer": null,
          "input": 149,
          "output": 53
        },
        {
          "answer": 20,
          "input": 149,
          "output": 84
        },
        {
          "answer": 6,
          "input": 149,
          "output": 62
        },
        {
          "answer": 2,
          "input": 149,
          "output": 59
        },
        {
          "answer": 7,
          "input": 149,
          "output": 79
        }
      ]
    },
    {
      "id": "Q13",
      "question": "A library receives 9 boxes of 24 books. It donates one quarter of these books and divides the rest equally among 6 shelves. How many books go on each shelf?",
      "expected": 27,
      "greedy": {
        "answer": null,
        "input": 147,
        "output": 28
      },
      "samples": [
        {
          "answer": 27,
          "input": 147,
          "output": 76
        },
        {
          "answer": null,
          "input": 147,
          "output": 82
        },
        {
          "answer": 27,
          "input": 147,
          "output": 84
        },
        {
          "answer": 36,
          "input": 147,
          "output": 30
        },
        {
          "answer": null,
          "input": 147,
          "output": 30
        },
        {
          "answer": null,
          "input": 147,
          "output": 70
        },
        {
          "answer": 36,
          "input": 147,
          "output": 33
        }
      ]
    },
    {
      "id": "Q14",
      "question": "A train leaves at 9:48 am and arrives at 12:13 pm on the same day. It stops for 17 minutes along the way. How many minutes is it moving?",
      "expected": 128,
      "greedy": {
        "answer": 125,
        "input": 152,
        "output": 109
      },
      "samples": [
        {
          "answer": null,
          "input": 152,
          "output": 84
        },
        {
          "answer": 151,
          "input": 152,
          "output": 73
        },
        {
          "answer": null,
          "input": 152,
          "output": 70
        },
        {
          "answer": 138,
          "input": 152,
          "output": 91
        },
        {
          "answer": 111,
          "input": 152,
          "output": 87
        },
        {
          "answer": 234,
          "input": 152,
          "output": 72
        },
        {
          "answer": 145,
          "input": 152,
          "output": 111
        }
      ]
    },
    {
      "id": "Q15",
      "question": "A baker has 98 eggs. Each cake uses 4 eggs and each pie uses 3 eggs. After baking 11 cakes, how many whole pies can the baker make with the remaining eggs?",
      "expected": 18,
      "greedy": {
        "answer": null,
        "input": 151,
        "output": 95
      },
      "samples": [
        {
          "answer": 18,
          "input": 151,
          "output": 114
        },
        {
          "answer": null,
          "input": 151,
          "output": 98
        },
        {
          "answer": 17,
          "input": 151,
          "output": 44
        },
        {
          "answer": 18,
          "input": 151,
          "output": 95
        },
        {
          "answer": null,
          "input": 151,
          "output": 92
        },
        {
          "answer": null,
          "input": 151,
          "output": 66
        },
        {
          "answer": null,
          "input": 151,
          "output": 95
        }
      ]
    },
    {
      "id": "Q16",
      "question": "Six friends each shake hands with every other friend exactly once. How many handshakes take place?",
      "expected": 15,
      "greedy": {
        "answer": null,
        "input": 129,
        "output": 12
      },
      "samples": [
        {
          "answer": null,
          "input": 129,
          "output": 12
        },
        {
          "answer": null,
          "input": 129,
          "output": 12
        },
        {
          "answer": null,
          "input": 129,
          "output": 12
        },
        {
          "answer": null,
          "input": 129,
          "output": 12
        },
        {
          "answer": 30,
          "input": 129,
          "output": 14
        },
        {
          "answer": null,
          "input": 129,
          "output": 12
        },
        {
          "answer": 30,
          "input": 129,
          "output": 14
        }
      ]
    }
  ]
};
