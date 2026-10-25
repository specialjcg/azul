module Types exposing
    ( AiTurn
    , Analysis
    , Cell
    , Color(..)
    , Floor
    , Game
    , Line
    , Move
    , MoveAnalysis
    , Player
    , SavedSeat
    , SeatGrant
    , SeatKind(..)
    , SeatView
    , Selection
    , SessionView
    , allColors
    )

{-| What the server sends: the game, the moves and the search statistics.
-}


type Color
    = Blue
    | Yellow
    | Red
    | Black
    | White


allColors : List Color
allColors =
    [ Blue, Yellow, Red, Black, White ]


{-| `factory` is `Nothing` for the center, `line` is `Nothing` for the floor.
-}
type alias Move =
    { factory : Maybe Int
    , color : Color
    , line : Maybe Int
    }


type alias Line =
    { capacity : Int
    , color : Maybe Color
    , count : Int
    }


type alias Cell =
    { color : Color
    , filled : Bool
    }


type alias Floor =
    { firstPlayerToken : Bool
    , tiles : List Color
    , penalty : Int
    }


type alias Player =
    { score : Int
    , lines : List Line
    , wall : List Cell
    , floor : Floor
    }


type alias Game =
    { id : Int
    , round : Int
    , currentPlayer : Int
    , over : Bool
    , winner : Maybe Int
    , factories : List (List Color)
    , center : List Color
    , firstPlayerTokenInCenter : Bool
    , players : List Player
    , legalMoves : List Move
    }


{-| Root statistics of one move; values are for the player to move.
-}
type alias MoveAnalysis =
    { move : Move
    , visits : Int
    , prior : Float
    , meanValue : Float
    }


{-| Moves are sorted by visits, most visited first.
-}
type alias Analysis =
    { value : Float
    , moves : List MoveAnalysis
    }


type alias AiTurn =
    { played : Move
    , analysis : Analysis
    , game : Game
    }


{-| Tiles the human took in hand: a color from a factory or the center.
-}
type alias Selection =
    { factory : Maybe Int
    , color : Color
    }


{-| Who plays a seat of a network session.
-}
type SeatKind
    = Human
    | Ai


{-| `name` is the account of the human holding the seat, `Nothing` for a
guest or the AI.
-}
type alias SeatView =
    { kind : SeatKind
    , taken : Bool
    , ready : Bool
    , name : Maybe String
    }


{-| A network session; `game` stays `Nothing` until every human is ready,
`version` grows with every change.
-}
type alias SessionView =
    { seats : List SeatView
    , game : Maybe Game
    , version : Int
    }


{-| The seat held in a session, `token` proving it to the server.
-}
type alias SavedSeat =
    { code : String
    , seat : Int
    , token : String
    }


type alias SeatGrant =
    { code : String
    , seat : Int
    , token : String
    , session : SessionView
    }
